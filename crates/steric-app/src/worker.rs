//! Cancel-safe background worker for heavy physics sweeps and Engineering Review Package exports.
//!
//! Keeps the 3D CAD viewport running smoothly at `60 fps` while multi-period adiabatic sweeps,
//! multi-temperature Langevin thermal stability sweeps, or multi-artifact review exports run on a
//! background thread (falling back cleanly to synchronous execution on `wasm32`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

#[cfg(not(target_arch = "wasm32"))]
use steric_eda::{EngineeringPackageOptions, EngineeringReport, write_engineering_package};
use steric_sim::{
    AdiabaticPoint, CircuitSpec, ThermalPoint, run_adiabatic_sweep, run_thermal_sweep,
};

/// Background job submitted from the UI thread.
pub enum WorkerJob {
    /// Multi-period adiabatic dissipation sweep.
    AdiabaticSweep {
        /// Monotonic job identifier to discard stale completions.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        job_id: u64,
        /// Circuit snapshot to simulate.
        spec: CircuitSpec,
        /// Reduced clock periods to sweep.
        periods: Vec<f64>,
    },
    /// Multi-temperature Langevin thermal stability sweep.
    ThermalSweep {
        /// Monotonic job identifier to discard stale completions.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        job_id: u64,
        /// Circuit snapshot to simulate.
        spec: CircuitSpec,
        /// Bath temperatures (K) to sweep.
        temps_k: Vec<f64>,
        /// Deterministic RNG seed.
        seed: u64,
    },
    /// Off-thread Engineering Review & Tapeout Package writer.
    #[cfg(not(target_arch = "wasm32"))]
    EngineeringPackage {
        /// Monotonic job identifier.
        job_id: u64,
        /// Target package directory.
        out_dir: PathBuf,
        /// Pre-computed quantitative engineering report.
        report: Box<EngineeringReport>,
        /// Circuit specification snapshot.
        spec: Box<CircuitSpec>,
        /// Bundle options (including GPU-captured PNG renders).
        opts: Box<EngineeringPackageOptions>,
    },
}

/// Completed result delivered back to the UI thread.
pub enum WorkerPayload {
    /// Completed adiabatic sweep result.
    AdiabaticSweep {
        /// Matching job identifier.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        job_id: u64,
        /// Sweep points or error string.
        result: Result<Vec<AdiabaticPoint>, String>,
    },
    /// Completed thermal stability sweep result.
    ThermalSweep {
        /// Matching job identifier.
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        job_id: u64,
        /// Sweep points or error string.
        result: Result<Vec<ThermalPoint>, String>,
    },
    /// Completed engineering review package export.
    #[cfg(not(target_arch = "wasm32"))]
    EngineeringPackage {
        /// Matching job identifier.
        job_id: u64,
        /// Output directory path label.
        dir_label: String,
        /// List of written relative artifact paths or error string.
        result: Result<Vec<String>, String>,
    },
}

/// Non-blocking worker handle polled from `on_pre_render`.
pub struct WorkbenchWorker {
    #[cfg(not(target_arch = "wasm32"))]
    tx: Sender<WorkerJob>,
    #[cfg(not(target_arch = "wasm32"))]
    rx: Receiver<WorkerPayload>,
    #[cfg(target_arch = "wasm32")]
    pending_wasm: Vec<WorkerPayload>,
    next_id: u64,
    in_flight: Option<(u64, String)>,
}

impl WorkbenchWorker {
    /// Spawns the persistent background worker thread (desktop) or creates an inline queue (`wasm32`).
    #[must_use]
    pub fn new() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
            let (res_tx, res_rx) = mpsc::channel::<WorkerPayload>();
            let _ = thread::Builder::new()
                .name("steric-worker".to_owned())
                .spawn(move || {
                    while let Ok(job) = job_rx.recv() {
                        let payload = execute_job(job);
                        if res_tx.send(payload).is_err() {
                            break;
                        }
                    }
                });
            Self {
                tx: job_tx,
                rx: res_rx,
                next_id: 1,
                in_flight: None,
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                pending_wasm: Vec::new(),
                next_id: 1,
                in_flight: None,
            }
        }
    }

    /// Returns a human-readable status message while a background job is running.
    #[must_use]
    pub fn busy_label(&self) -> Option<&str> {
        self.in_flight.as_ref().map(|(_, s)| s.as_str())
    }

    /// Submits an adiabatic dissipation sweep.
    pub fn submit_adiabatic_sweep(&mut self, spec: CircuitSpec, periods: Vec<f64>) -> u64 {
        let job_id = self.alloc_id("Running adiabatic sweep…");
        self.dispatch(WorkerJob::AdiabaticSweep {
            job_id,
            spec,
            periods,
        });
        job_id
    }

    /// Submits a thermal stability sweep.
    pub fn submit_thermal_sweep(&mut self, spec: CircuitSpec, temps_k: Vec<f64>, seed: u64) -> u64 {
        let job_id = self.alloc_id("Running thermal stability sweep…");
        self.dispatch(WorkerJob::ThermalSweep {
            job_id,
            spec,
            temps_k,
            seed,
        });
        job_id
    }

    /// Submits an off-thread Engineering Review Package export.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_engineering_package(
        &mut self,
        out_dir: PathBuf,
        report: EngineeringReport,
        spec: CircuitSpec,
        opts: EngineeringPackageOptions,
    ) -> u64 {
        let job_id = self.alloc_id("Writing engineering review package…");
        self.dispatch(WorkerJob::EngineeringPackage {
            job_id,
            out_dir,
            report: Box::new(report),
            spec: Box::new(spec),
            opts: Box::new(opts),
        });
        job_id
    }

    /// Drains all completed worker payloads without blocking the UI thread.
    pub fn poll_results(&mut self) -> Vec<WorkerPayload> {
        let mut out = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        {
            while let Ok(payload) = self.rx.try_recv() {
                let done_id = payload_job_id(&payload);
                if self
                    .in_flight
                    .as_ref()
                    .is_some_and(|(id, _)| *id == done_id)
                {
                    self.in_flight = None;
                }
                out.push(payload);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            out.append(&mut self.pending_wasm);
            self.in_flight = None;
        }
        out
    }

    fn alloc_id(&mut self, label: &str) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.in_flight = Some((id, label.to_owned()));
        id
    }

    fn dispatch(&mut self, job: WorkerJob) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.tx.send(job).is_err() {
                self.in_flight = None;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let payload = execute_job(job);
            self.pending_wasm.push(payload);
            self.in_flight = None;
        }
    }
}

impl Default for WorkbenchWorker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn payload_job_id(payload: &WorkerPayload) -> u64 {
    match payload {
        WorkerPayload::AdiabaticSweep { job_id, .. }
        | WorkerPayload::ThermalSweep { job_id, .. }
        | WorkerPayload::EngineeringPackage { job_id, .. } => *job_id,
    }
}

fn execute_job(job: WorkerJob) -> WorkerPayload {
    match job {
        WorkerJob::AdiabaticSweep {
            job_id,
            spec,
            periods,
        } => {
            let result = run_adiabatic_sweep(&spec, &periods).map_err(|e| e.to_string());
            WorkerPayload::AdiabaticSweep { job_id, result }
        }
        WorkerJob::ThermalSweep {
            job_id,
            spec,
            temps_k,
            seed,
        } => {
            let result = run_thermal_sweep(&spec, &temps_k, seed).map_err(|e| e.to_string());
            WorkerPayload::ThermalSweep { job_id, result }
        }
        #[cfg(not(target_arch = "wasm32"))]
        WorkerJob::EngineeringPackage {
            job_id,
            out_dir,
            report,
            spec,
            opts,
        } => {
            let dir_label = out_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("review_package")
                .to_owned();
            let result = write_engineering_package(&out_dir, &report, &spec, &opts);
            WorkerPayload::EngineeringPackage {
                job_id,
                dir_label,
                result,
            }
        }
    }
}
