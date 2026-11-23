//! Terminal dashboard. Plain counters on the hot path: no atomics, no locks.

use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct Metrics {
    pub total: u64,
    pub bypassed: u64,
    pub triggered: u64,
    pub s1_sum_ms: f64,
    pub s1_max_ms: f64,
    pub s2_sum_ms: f64,
    pub s2_max_ms: f64,
    pub trigger_e2e_sum_ms: f64,
    pub rejects: u64,
    pub reviews: u64,
    recent: VecDeque<String>,
}

impl Metrics {
    pub fn new() -> Self {
        Self { recent: VecDeque::with_capacity(12), ..Default::default() }
    }

    pub fn record_bypass(&mut self, s1_ms: f64) {
        self.total += 1;
        self.bypassed += 1;
        self.s1_sum_ms += s1_ms;
        self.s1_max_ms = self.s1_max_ms.max(s1_ms);
    }

    pub fn record_trigger(&mut self, s1_ms: f64, s2_ms: f64, e2e_ms: f64, rejected: bool, reviewed: bool) {
        self.total += 1;
        self.triggered += 1;
        self.s1_sum_ms += s1_ms;
        self.s1_max_ms = self.s1_max_ms.max(s1_ms);
        self.s2_sum_ms += s2_ms;
        self.s2_max_ms = self.s2_max_ms.max(s2_ms);
        self.trigger_e2e_sum_ms += e2e_ms;
        if rejected { self.rejects += 1; }
        if reviewed { self.reviews += 1; }
    }

    pub fn push_recent(&mut self, line: String) {
        if self.recent.len() == 12 {
            self.recent.pop_front();
        }
        self.recent.push_back(line);
    }

    fn bypass_rate(&self) -> f64 {
        if self.total == 0 { 0.0 } else { self.bypassed as f64 / self.total as f64 * 100.0 }
    }

    fn avg_s1(&self) -> f64 {
        if self.total == 0 { 0.0 } else { self.s1_sum_ms / self.total as f64 }
    }

    fn avg_s2(&self) -> f64 {
        if self.triggered == 0 { 0.0 } else { self.s2_sum_ms / self.triggered as f64 }
    }

    fn avg_trigger_e2e(&self) -> f64 {
        if self.triggered == 0 { 0.0 } else { self.trigger_e2e_sum_ms / self.triggered as f64 }
    }

    /// Resident set size from the kernel. On Linux this is the real physical
    /// memory held by the process, the number that matters on an 8 GB edge box.
    pub fn rss_kb() -> u64 {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
                for line in text.lines() {
                    if let Some(rest) = line.strip_prefix("VmRSS:") {
                        if let Some(kb) = rest.trim().split_whitespace().next() {
                            return kb.parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        0
    }

    pub fn print_live(&self) {
        print!("\x1b[2J\x1b[H");
        self.print_body();
        println!("\nRecent events:");
        for line in &self.recent {
            println!("  {}", line);
        }
    }

    /// System-wide RAM in use (MemTotal - MemAvailable), which includes a
    /// separately running llama-server. On Linux this is the honest "total
    /// RAM footprint" for the whole cascade, not just this process.
    pub fn system_used_mib() -> f64 {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
                let mut total = 0.0;
                let mut available = 0.0;
                for line in text.lines() {
                    let mut parts = line.split_whitespace();
                    let key = parts.next().unwrap_or("");
                    let kb = parts.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                    match key {
                        "MemTotal:" => total = kb,
                        "MemAvailable:" => available = kb,
                        _ => {}
                    }
                }
                if total > 0.0 {
                    return (total - available) / 1024.0;
                }
            }
        }
        0.0
    }

    pub fn print_summary(&self, ledger_blocks: usize, model_bytes: u64) {
        println!();
        self.print_body();
        println!("  Ledger blocks ........................... {}", ledger_blocks);
        println!("  Model file .............................. {:.1} KiB", model_bytes as f64 / 1024.0);
        println!("  RSS (this process) ...................... {:.1} MiB", Self::rss_kb() as f64 / 1024.0);
        println!("  System RAM in use (incl. VLM) ........... {:.1} MiB", Self::system_used_mib());
        println!("{}", "=".repeat(56));
    }

    fn print_body(&self) {
        println!("{}", "=".repeat(56));
        println!("  CascadeQA-RS  |  edge inspection summary");
        println!("{}", "-".repeat(56));
        println!("  Total inspected ......................... {}", self.total);
        println!(
            "  VLM bypassed (Stage 1 only) ............ {} ({:.1}%)",
            self.bypassed,
            self.bypass_rate()
        );
        println!("  VLM dispatched .......................... {}", self.triggered);
        println!("  Stage-1 latency ......................... {:.2} ms avg / {:.2} ms max", self.avg_s1(), self.s1_max_ms);
        println!("  Stage-2 dispatch ........................ {:.2} ms avg / {:.2} ms max", self.avg_s2(), self.s2_max_ms);
        println!("  Stage-2 trigger path (E2E) .............. {:.2} ms avg", self.avg_trigger_e2e());
        println!("  Dispositions ............................ {} reject / {} review", self.rejects, self.reviews);
        if self.total == 0 {
            println!("{}", "-".repeat(56));
        }
    }
}
