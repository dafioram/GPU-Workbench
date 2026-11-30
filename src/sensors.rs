//! Hardware telemetry: NVML for NVIDIA (Windows + Linux), amdgpu sysfs for
//! AMD on Linux. Anything else reports "not available".

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One telemetry reading. Every field is optional because support varies.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    pub t: f64,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub util_pct: Option<f64>,
    pub mem_util_pct: Option<f64>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    pub core_mhz: Option<f64>,
    pub mem_mhz: Option<f64>,
    pub fan_pct: Option<f64>,
}

/// Static facts the sensor library knows that wgpu doesn't.
#[derive(Clone, Debug, Default)]
pub struct StaticInfo {
    pub source: String,
    pub extra: Vec<(String, String)>,
}

#[allow(clippy::large_enum_variant)] // one instance per app; boxing buys nothing
enum Backend {
    Nvml {
        nvml: Nvml,
        index: u32,
    },
    #[cfg(target_os = "linux")]
    AmdSysfs {
        dev: std::path::PathBuf,
        hwmon: Option<std::path::PathBuf>,
    },
    None,
}

pub struct Sensor {
    backend: Backend,
    /// Why no sensor backend is available (shown in the UI and log).
    note: Option<String>,
}

struct VramInfo {
    used: u64,
    total: u64,
}

/// VRAM usage via NVML. nvml-wrapper calls nvmlDeviceGetMemoryInfo_v2, which
/// older drivers (e.g. 47x for Kepler) don't export; fall back to the original
/// nvmlDeviceGetMemoryInfo, which every NVML version has.
fn nvml_memory(d: &nvml_wrapper::Device) -> Result<VramInfo, String> {
    let v2_err = match d.memory_info() {
        Ok(m) => {
            return Ok(VramInfo {
                used: m.used,
                total: m.total,
            });
        }
        Err(e) => e.to_string(),
    };
    let Ok(f) = d.nvml().lib().nvmlDeviceGetMemoryInfo.as_ref() else {
        return Err(v2_err);
    };
    let mut m = nvml_wrapper_sys::bindings::nvmlMemory_t {
        total: 0,
        free: 0,
        used: 0,
    };
    // SAFETY: `f` is the NVML v1 entry point loaded by nvml-wrapper, `handle`
    // is a live device handle from the same library, `m` is a valid out-pointer.
    let rc = unsafe { f(d.handle(), &mut m) };
    if rc == 0 {
        Ok(VramInfo {
            used: m.used,
            total: m.total,
        })
    } else {
        Err(format!("{v2_err}; v1 fallback returned NVML error {rc}"))
    }
}

/// Normalises the PCI domain too: NVML uses eight hex digits, sysfs four.
/// Keep the domain so identical bus numbers in different PCI domains stay distinct.
fn bus_key(id: &str) -> Option<(u32, u8, u8, u8)> {
    let id = id.trim();
    let parts: Vec<_> = id.split(':').collect();
    let (domain, bus, slot) = match parts.as_slice() {
        [domain, bus, slot] => (u32::from_str_radix(domain, 16).ok()?, *bus, *slot),
        [bus, slot] => (0, *bus, *slot),
        _ => return None,
    };
    let (device, function) = slot.split_once('.')?;
    let device = u8::from_str_radix(device, 16).ok()?;
    let function = u8::from_str_radix(function, 16).ok()?;
    if device > 31 || function > 7 {
        return None;
    }
    Some((domain, u8::from_str_radix(bus, 16).ok()?, device, function))
}

/// Without a bus ID, only an unambiguous name or a sole NVML device is safe.
fn nvml_index(info: &wgpu::AdapterInfo, devices: &[(u32, String, String)]) -> Result<u32, String> {
    if !info.device_pci_bus_id.is_empty() {
        let bus = bus_key(&info.device_pci_bus_id)
            .ok_or_else(|| "invalid adapter PCI bus ID".to_string())?;
        return devices
            .iter()
            .find(|(_, _, id)| bus_key(id) == Some(bus))
            .map(|(index, _, _)| *index)
            .ok_or_else(|| format!("NVML has no device at {}", info.device_pci_bus_id));
    }
    let name = info.name.to_ascii_lowercase();
    let matching: Vec<_> = devices
        .iter()
        .filter(|(_, n, _)| {
            let n = n.to_ascii_lowercase();
            !name.is_empty() && !n.is_empty() && (name.contains(&n) || n.contains(&name))
        })
        .collect();
    if matching.len() == 1 {
        return Ok(matching[0].0);
    }
    if devices.len() == 1 {
        return Ok(devices[0].0);
    }
    Err("NVML device cannot be matched unambiguously to this adapter".into())
}

impl Sensor {
    /// Finds the sensor matching a wgpu adapter: by PCI bus id when wgpu reports
    /// one, otherwise by unambiguous name/device ID or a sole device. Ambiguous
    /// matches disable telemetry instead of showing another card's readings.
    pub fn for_adapter(info: &wgpu::AdapterInfo) -> Sensor {
        let mut note = None;
        if crate::gpu::is_nvidia(info) {
            match Self::try_nvml(info) {
                Ok(s) => return s,
                Err(e) => note = Some(e),
            }
        }
        #[cfg(target_os = "linux")]
        if crate::gpu::is_amd(info) {
            match amd_sysfs_device(std::path::Path::new("/sys/class/drm"), info) {
                Ok(dev) => {
                    let hwmon = hwmon_dir(&dev);
                    return Sensor {
                        backend: Backend::AmdSysfs { dev, hwmon },
                        note: None,
                    };
                }
                Err(e) => note = Some(e),
            }
        }
        Sensor {
            backend: Backend::None,
            note: Some(note.unwrap_or_else(|| unsupported_reason(info))),
        }
    }

    fn try_nvml(info: &wgpu::AdapterInfo) -> Result<Sensor, String> {
        let nvml = Nvml::init().map_err(|e| format!("NVML failed to load: {e}"))?;
        let count = nvml
            .device_count()
            .map_err(|e| format!("NVML device count failed: {e}"))?;
        let mut devices = Vec::new();
        for i in 0..count {
            if let Ok(d) = nvml.device_by_index(i) {
                devices.push((
                    i,
                    d.name().unwrap_or_default(),
                    d.pci_info().map(|pci| pci.bus_id).unwrap_or_default(),
                ));
            }
        }
        let index = nvml_index(info, &devices)?;
        Ok(Sensor {
            backend: Backend::Nvml { nvml, index },
            note: None,
        })
    }

    pub fn available(&self) -> bool {
        !matches!(self.backend, Backend::None)
    }

    pub fn static_info(&self) -> StaticInfo {
        match &self.backend {
            Backend::Nvml { nvml, index } => {
                let mut extra = Vec::new();
                if let Ok(v) = nvml.sys_driver_version() {
                    extra.push(("Driver".into(), v));
                }
                if let Ok(d) = nvml.device_by_index(*index) {
                    if let Ok(m) = nvml_memory(&d) {
                        extra.push(("VRAM".into(), crate::gpu::fmt_bytes(m.total)));
                    }
                    if let Ok(cc) = d.cuda_compute_capability() {
                        extra.push((
                            "Compute capability".into(),
                            format!("{}.{}", cc.major, cc.minor),
                        ));
                    }
                    if let (Ok(g), Ok(m)) = (
                        d.max_clock_info(Clock::Graphics),
                        d.max_clock_info(Clock::Memory),
                    ) {
                        extra.push(("Max clocks".into(), format!("{g} MHz core / {m} MHz mem")));
                    }
                    if let Ok(p) = d.enforced_power_limit() {
                        extra.push(("Power limit".into(), format!("{:.0} W", p as f64 / 1000.0)));
                    }
                    if let (Ok(g), Ok(w)) = (d.current_pcie_link_gen(), d.current_pcie_link_width())
                    {
                        extra.push(("PCIe link".into(), format!("Gen{g} x{w}")));
                    }
                    if let Ok(pci) = d.pci_info() {
                        extra.push(("PCI bus".into(), pci.bus_id));
                    }
                }
                StaticInfo {
                    source: "NVML".into(),
                    extra,
                }
            }
            #[cfg(target_os = "linux")]
            Backend::AmdSysfs { dev, .. } => {
                let mut extra = Vec::new();
                if let Some(t) = read_u64(&dev.join("mem_info_vram_total")) {
                    extra.push(("VRAM".into(), crate::gpu::fmt_bytes(t)));
                }
                if let Ok(w) = std::fs::read_to_string(dev.join("current_link_width")) {
                    let s =
                        std::fs::read_to_string(dev.join("current_link_speed")).unwrap_or_default();
                    extra.push(("PCIe link".into(), format!("{} x{}", s.trim(), w.trim())));
                }
                if let Ok(p) = std::fs::canonicalize(dev) {
                    extra.push(("sysfs".into(), p.display().to_string()));
                }
                StaticInfo {
                    source: "amdgpu sysfs".into(),
                    extra,
                }
            }
            Backend::None => StaticInfo {
                source: self.note.clone().unwrap_or_else(|| "none".into()),
                extra: vec![],
            },
        }
    }

    pub fn sample(&self, t: f64) -> Sample {
        let mut s = Sample {
            t,
            ..Default::default()
        };
        match &self.backend {
            Backend::Nvml { nvml, index } => {
                if let Ok(d) = nvml.device_by_index(*index) {
                    // Some legacy GeForce drivers answer 0 instead of "not supported";
                    // a running GPU is never at 0 °C.
                    s.temp_c = d
                        .temperature(TemperatureSensor::Gpu)
                        .ok()
                        .filter(|&v| v > 0)
                        .map(|v| v as f64);
                    s.power_w = d.power_usage().ok().map(|mw| mw as f64 / 1000.0);
                    s.power_limit_w = d.enforced_power_limit().ok().map(|mw| mw as f64 / 1000.0);
                    if let Ok(u) = d.utilization_rates() {
                        s.util_pct = Some(u.gpu as f64);
                        s.mem_util_pct = Some(u.memory as f64);
                    }
                    if let Ok(m) = nvml_memory(&d) {
                        s.vram_used = Some(m.used);
                        s.vram_total = Some(m.total);
                    }
                    s.core_mhz = d.clock_info(Clock::Graphics).ok().map(|v| v as f64);
                    s.mem_mhz = d.clock_info(Clock::Memory).ok().map(|v| v as f64);
                    s.fan_pct = d.fan_speed(0).ok().map(|v| v as f64);
                }
            }
            #[cfg(target_os = "linux")]
            Backend::AmdSysfs { dev, hwmon } => {
                s.vram_used = read_u64(&dev.join("mem_info_vram_used"));
                s.vram_total = read_u64(&dev.join("mem_info_vram_total"));
                s.util_pct = read_u64(&dev.join("gpu_busy_percent")).map(|v| v as f64);
                s.mem_util_pct = read_u64(&dev.join("mem_busy_percent")).map(|v| v as f64);
                s.core_mhz = read_active_clock(&dev.join("pp_dpm_sclk"));
                s.mem_mhz = read_active_clock(&dev.join("pp_dpm_mclk"));
                if let Some(hw) = hwmon {
                    // Temperature is signed in the hwmon ABI.
                    s.temp_c = std::fs::read_to_string(hw.join("temp1_input"))
                        .ok()
                        .and_then(|v| v.trim().parse::<i64>().ok())
                        .map(|v| v as f64 / 1000.0);
                    s.core_mhz = read_u64(&hw.join("freq1_input"))
                        .map(|v| v as f64 / 1e6)
                        .or(s.core_mhz);
                    s.mem_mhz = read_u64(&hw.join("freq2_input"))
                        .map(|v| v as f64 / 1e6)
                        .or(s.mem_mhz);
                    s.power_w = read_u64(&hw.join("power1_average"))
                        .or_else(|| read_u64(&hw.join("power1_input")))
                        .map(|uw| uw as f64 / 1e6);
                    s.power_limit_w = read_u64(&hw.join("power1_cap")).map(|uw| uw as f64 / 1e6);
                    // amdgpu uses a 0..255 PWM scale, including kernels that
                    // don't expose the optional pwm1_max attribute.
                    let max = read_u64(&hw.join("pwm1_max")).unwrap_or(255);
                    if let Some(pwm) = read_u64(&hw.join("pwm1"))
                        && max > 0
                        && pwm <= max
                    {
                        s.fan_pct = Some(pwm as f64 * 100.0 / max as f64);
                    }
                }
            }
            Backend::None => {}
        }
        s
    }

    /// One line per reading: its value, or the driver's error for it. Logged
    /// when an adapter is selected so missing sensors can be diagnosed.
    pub fn diagnose(&self) -> Vec<String> {
        fn show<T: std::fmt::Debug, E: std::fmt::Display>(name: &str, r: Result<T, E>) -> String {
            match r {
                Ok(v) => format!("{name}: {v:?}"),
                Err(e) => format!("{name}: unavailable ({e})"),
            }
        }
        match &self.backend {
            Backend::Nvml { nvml, index } => {
                let mut v = vec![show("driver", nvml.sys_driver_version())];
                match nvml.device_by_index(*index) {
                    Ok(d) => {
                        v.push(show("name", d.name()));
                        v.push(show("temperature", d.temperature(TemperatureSensor::Gpu)));
                        v.push(show("power (mW)", d.power_usage()));
                        v.push(show("power limit (mW)", d.enforced_power_limit()));
                        v.push(show(
                            "utilization",
                            d.utilization_rates().map(|u| (u.gpu, u.memory)),
                        ));
                        v.push(match nvml_memory(&d) {
                            Ok(m) => format!(
                                "memory: {} used / {}",
                                crate::gpu::fmt_bytes(m.used),
                                crate::gpu::fmt_bytes(m.total)
                            ),
                            Err(e) => format!("memory: unavailable ({e})"),
                        });
                        v.push(show("core clock", d.clock_info(Clock::Graphics)));
                        v.push(show("memory clock", d.clock_info(Clock::Memory)));
                        v.push(show("fan", d.fan_speed(0)));
                    }
                    Err(e) => v.push(format!("device #{index}: unavailable ({e})")),
                }
                v
            }
            #[cfg(target_os = "linux")]
            Backend::AmdSysfs { dev, hwmon } => {
                let sample = self.sample(0.0);
                vec![
                    format!("amdgpu sysfs at {}", dev.display()),
                    format!(
                        "hwmon: {}",
                        hwmon
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "unavailable".into())
                    ),
                    format!(
                        "temperature (C): {:?}; power (W): {:?}; fan (% PWM): {:?}",
                        sample.temp_c, sample.power_w, sample.fan_pct
                    ),
                    format!(
                        "clocks (MHz): {:?} core / {:?} memory; VRAM: {:?} used / {:?}",
                        sample.core_mhz, sample.mem_mhz, sample.vram_used, sample.vram_total
                    ),
                ]
            }
            // The reason is already on the "Selected ... sensors:" line.
            Backend::None => Vec::new(),
        }
    }

    /// Free VRAM in bytes, if known — used to size the VRAM test.
    pub fn vram_free(&self) -> Option<u64> {
        let s = self.sample(0.0);
        Some(s.vram_total?.saturating_sub(s.vram_used?))
    }
}

#[cfg(target_os = "linux")]
fn read_u64(p: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

/// Match only DRM card nodes (not connector/render nodes). A known PCI bus
/// must match exactly; never size a VRAM test from another GPU's free memory.
#[cfg(target_os = "linux")]
fn amd_sysfs_device(
    root: &std::path::Path,
    info: &wgpu::AdapterInfo,
) -> Result<std::path::PathBuf, String> {
    let mut devices = Vec::new();
    for entry in std::fs::read_dir(root)
        .map_err(|e| format!("cannot read {}: {e}", root.display()))?
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(number) = name.strip_prefix("card") else {
            continue;
        };
        if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let dev = entry.path().join("device");
        if read_hex(&dev.join("vendor")) != Some(0x1002) {
            continue;
        }
        devices.push(dev);
    }
    if !info.device_pci_bus_id.is_empty() {
        let bus = bus_key(&info.device_pci_bus_id)
            .ok_or_else(|| "invalid adapter PCI bus ID".to_string())?;
        return devices
            .into_iter()
            .find(|dev| {
                std::fs::canonicalize(dev)
                    .ok()
                    .and_then(|p| p.file_name().and_then(|n| n.to_str()).and_then(bus_key))
                    == Some(bus)
            })
            .ok_or_else(|| format!("no AMD sysfs device at {}", info.device_pci_bus_id));
    }
    // Vulkan may lack the PCI bus extension; use a unique device ID then.
    if info.device != 0 {
        devices.retain(|dev| read_hex(&dev.join("device")) == Some(info.device));
    }
    if devices.len() == 1 {
        return Ok(devices.remove(0));
    }
    Err("no unambiguous AMD sysfs device for this adapter (PCI bus ID unavailable)".into())
}

#[cfg(target_os = "linux")]
fn read_hex(p: &std::path::Path) -> Option<u32> {
    let text = std::fs::read_to_string(p).ok()?;
    u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
}

#[cfg(target_os = "linux")]
fn hwmon_dir(dev: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::read_dir(dev.join("hwmon"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| std::fs::read_to_string(p.join("name")).is_ok_and(|name| name.trim() == "amdgpu"))
}

/// pp_dpm_* lists levels like "1: 1800Mhz *"; the starred one is active.
#[cfg(target_os = "linux")]
fn read_active_clock(p: &std::path::Path) -> Option<f64> {
    let text = std::fs::read_to_string(p).ok()?;
    let line = text.lines().find(|l| l.trim_end().ends_with('*'))?;
    let mhz = line.split_whitespace().nth(1)?.to_ascii_lowercase();
    mhz.trim_end_matches("mhz").parse().ok()
}

/// Why no sensor source is available for this adapter, in words for the log
/// and the telemetry panel.
fn unsupported_reason(info: &wgpu::AdapterInfo) -> String {
    let why = if crate::gpu::is_amd(info) {
        if cfg!(windows) {
            "AMD sensors on Windows are not supported yet"
        } else {
            "no amdgpu sysfs entry for this card"
        }
    } else if crate::gpu::is_nvidia(info) {
        "NVML is not available"
    } else {
        "no sensor support for this GPU vendor yet"
    };
    format!("none: {why}")
}

/// Seconds since the program started; shared time base for every plot.
pub fn clock() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Rolling telemetry history shared between the sampler thread and the UI.
pub type History = Arc<Mutex<Vec<Sample>>>;

/// Samples every `period` until `stop` is set. Keeps the last ~10 minutes.
pub fn spawn_sampler(
    sensor: Sensor,
    history: History,
    period: Duration,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let max_len = (600.0 / period.as_secs_f64()) as usize;
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let s = sensor.sample(clock());
            if let Ok(mut h) = history.lock() {
                h.push(s);
                if h.len() > max_len {
                    let excess = h.len() - max_len;
                    h.drain(..excess);
                }
            }
            std::thread::sleep(period);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(vendor: u32, name: &str) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.into(),
            vendor,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: None,
            limit_bucket: None,
        }
    }

    #[test]
    fn unsupported_vendor_says_so() {
        assert_eq!(
            unsupported_reason(&adapter(0x8086, "Intel UHD")),
            "none: no sensor support for this GPU vendor yet"
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn amd_without_sysfs_says_so() {
        assert_eq!(
            unsupported_reason(&adapter(0x1002, "AMD Radeon RX 6750 XT")),
            "none: no amdgpu sysfs entry for this card"
        );
    }

    #[test]
    fn nvml_matching_rejects_wrong_or_ambiguous_cards() {
        let devices = vec![
            (0, "NVIDIA RTX".into(), "00000000:01:00.0".into()),
            (1, "NVIDIA RTX".into(), "00000001:01:00.0".into()),
        ];
        let mut info = adapter(0x10de, "NVIDIA RTX");
        assert!(nvml_index(&info, &devices).is_err());
        info.device_pci_bus_id = "0001:01:00.0".into();
        assert_eq!(nvml_index(&info, &devices), Ok(1));
        info.device_pci_bus_id = "0000:02:00.0".into();
        assert!(nvml_index(&info, &devices).is_err());
        assert!(nvml_index(&info, &devices[..1]).is_err());
        info.device_pci_bus_id.clear();
        assert_eq!(nvml_index(&info, &devices[..1]), Ok(0));
    }

    #[cfg(target_os = "linux")]
    mod linux {
        use super::*;
        use std::path::{Path, PathBuf};

        struct Fixture(PathBuf);
        impl Fixture {
            fn new() -> Self {
                static ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let path = std::env::temp_dir().join(format!(
                    "workbench-sysfs-{}-{}",
                    std::process::id(),
                    ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                ));
                std::fs::create_dir(&path).unwrap();
                Self(path)
            }
            fn card(&self, card: &str, bus: &str, id: &str) -> PathBuf {
                let device = self.0.join("pci").join(bus);
                std::fs::create_dir_all(&device).unwrap();
                write(&device, "vendor", "0x1002");
                write(&device, "device", id);
                let card = self.0.join("drm").join(card);
                std::fs::create_dir_all(&card).unwrap();
                std::os::unix::fs::symlink(&device, card.join("device")).unwrap();
                device
            }
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        fn write(dir: &Path, name: &str, text: &str) {
            std::fs::write(dir.join(name), text).unwrap();
        }

        #[test]
        fn sysfs_matching_preserves_domains_and_requires_unique_fallback() {
            let fixture = Fixture::new();
            let first = fixture.card("card0", "0000:03:00.0", "0x73df");
            let second = fixture.card("card2", "0001:03:00.0", "0x73df");
            let root = fixture.0.join("drm");
            let mut info = adapter(0x1002, "AMD Radeon");
            info.device_pci_bus_id = "00000001:03:00.0".into();
            assert_eq!(
                std::fs::canonicalize(amd_sysfs_device(&root, &info).unwrap()).unwrap(),
                second
            );
            info.device_pci_bus_id = "0000:04:00.0".into();
            assert!(amd_sysfs_device(&root, &info).is_err());
            info.device_pci_bus_id.clear();
            info.device = 0x73df;
            assert!(amd_sysfs_device(&root, &info).is_err());
            write(&first, "device", "0x744c");
            assert_eq!(
                std::fs::canonicalize(amd_sysfs_device(&root, &info).unwrap()).unwrap(),
                second
            );
            info.device = 0xffff;
            assert!(amd_sysfs_device(&root, &info).is_err());
            // Connector nodes must never be counted as additional cards.
            fixture.card("card2-DP-1", "0000:05:00.0", "0x73df");
            info.device = 0x73df;
            assert!(amd_sysfs_device(&root, &info).is_ok());
        }

        #[test]
        fn amd_sample_handles_partial_sysfs_and_hwmon_units() {
            let fixture = Fixture::new();
            let dev = fixture.card("card1", "0000:03:00.0", "0x73df");
            // No VRAM attributes: temperature sensors should still work.
            let unrelated = dev.join("hwmon/hwmon0");
            let hw = dev.join("hwmon/hwmon5");
            std::fs::create_dir_all(&unrelated).unwrap();
            std::fs::create_dir_all(&hw).unwrap();
            write(&unrelated, "name", "other");
            write(&unrelated, "temp1_input", "999000");
            write(&hw, "name", "amdgpu\n");
            write(&hw, "temp1_input", "-1000");
            write(&hw, "power1_input", "42000000");
            write(&hw, "power1_cap", "120000000");
            write(&hw, "freq1_input", "1234000000");
            write(&hw, "freq2_input", "987000000");
            write(&hw, "pwm1", "128");
            write(&dev, "pp_dpm_sclk", "0: 500Mhz\n1: 1500Mhz *\n");
            let sensor = Sensor {
                backend: Backend::AmdSysfs {
                    hwmon: hwmon_dir(&dev),
                    dev: dev.clone(),
                },
                note: None,
            };
            let s = sensor.sample(1.0);
            assert_eq!(s.temp_c, Some(-1.0));
            assert_eq!(s.power_w, Some(42.0));
            assert_eq!(s.power_limit_w, Some(120.0));
            assert_eq!(s.core_mhz, Some(1234.0));
            assert_eq!(s.mem_mhz, Some(987.0));
            assert!((s.fan_pct.unwrap() - 128.0 * 100.0 / 255.0).abs() < 0.001);
            assert_eq!(sensor.vram_free(), None);
            write(&hw, "freq1_input", "unavailable");
            write(&hw, "pwm1_max", "0");
            assert_eq!(sensor.sample(0.0).core_mhz, Some(1500.0));
            assert_eq!(sensor.sample(0.0).fan_pct, None);
            write(&dev, "mem_info_vram_total", "1024");
            write(&dev, "mem_info_vram_used", "256");
            assert_eq!(sensor.vram_free(), Some(768));
        }
    }

    #[test]
    fn bus_ids_match_across_formats() {
        assert_eq!(bus_key("00000000:01:00.0"), bus_key("0000:01:00.0"));
        assert_eq!(bus_key("0000:0A:00.0"), Some((0, 10, 0, 0)));
        assert_ne!(bus_key("0000:01:00.0"), bus_key("0000:02:00.0"));
        assert_ne!(bus_key("0000:01:00.0"), bus_key("0001:01:00.0"));
        assert_eq!(bus_key("01:00.0"), bus_key("0000:01:00.0"));
        assert_eq!(bus_key(""), None);
        assert_eq!(bus_key("garbage"), None);
    }
}
