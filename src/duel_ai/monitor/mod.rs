//! Opt-in CLI monitoring. A scoped session observes work on its calling thread;
//! other library users need no changes and pay no hardware sampling cost.
mod cpu;
mod dashboard;
mod gpu;
mod io;
mod memory;
mod metrics;
mod progress;

use dashboard::End;
use metrics::Metrics;
use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::{mpsc, Arc, Mutex},
    thread::{self, JoinHandle},
};

thread_local! {
    static CURRENT: RefCell<Option<Arc<Mutex<Metrics>>>> = const { RefCell::new(None) };
}

/// Owns the sampling worker. Dropping it on any error stops the worker.
pub struct Session {
    previous: Option<Arc<Mutex<Metrics>>>,
    sender: mpsc::Sender<End>,
    worker: Option<JoinHandle<()>>,
    completed: bool,
    // A session must be dropped on the thread that installed it.
    _local: PhantomData<Rc<()>>,
}

impl Session {
    pub fn start() -> Self {
        let shared = Arc::new(Mutex::new(Metrics::new()));
        let previous = CURRENT.with(|slot| slot.replace(Some(shared.clone())));
        let (sender, receiver) = mpsc::channel();
        let worker = match thread::Builder::new()
            .name("duelzero-monitor".into())
            .spawn(move || dashboard::run(shared, receiver))
        {
            Ok(worker) => Some(worker),
            Err(err) => {
                eprintln!("Monitoring unavailable: {err}");
                None
            }
        };
        Self {
            previous,
            sender,
            worker,
            completed: false,
            _local: PhantomData,
        }
    }
    pub fn complete(mut self) {
        self.completed = true;
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        CURRENT.with(|slot| {
            slot.replace(self.previous.take());
        });
        let end = if self.completed {
            End::Complete
        } else {
            End::Interrupted
        };
        let _ = self.sender.send(end);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn update(f: impl FnOnce(&mut Metrics)) {
    CURRENT.with(|slot| {
        if let Some(shared) = slot.borrow().as_ref() {
            if let Ok(mut m) = shared.lock() {
                f(&mut m);
            }
        }
    });
}
pub(crate) fn stage(name: &'static str, total: Option<usize>) {
    update(|m| m.stage(name, total.map(|n| n as u64)));
}
pub(crate) fn advance(done: usize) {
    update(|m| m.done = done as u64);
}
pub(crate) fn begin_training(epochs: u64, completed: u64, steps: u64, lr: f32) {
    update(|m| {
        m.epochs = Some(epochs);
        m.absolute_epoch = completed;
        m.steps = steps;
        m.learning_rate = Some(lr);
    });
}
pub(crate) fn begin_epoch(epoch: u64, batches: usize) {
    update(|m| m.begin_epoch(epoch, batches as u64));
}
pub(crate) fn batch_finished(
    batch: usize,
    tokens: usize,
    steps: u64,
    batch_loss: f32,
    mean_loss: f32,
) {
    update(|m| m.batch_finished(batch as u64, tokens as u64, steps, batch_loss, mean_loss));
}
pub(crate) fn validation(done: usize, mean_loss: f32) {
    update(|m| {
        m.done = done as u64;
        m.validation_loss = Some(mean_loss);
    });
}
pub(crate) fn epoch_saved() {
    update(|m| {
        m.done = 1;
        m.saved += 1;
    });
}

pub(crate) fn model_info(info: String) {
    update(|m| m.model_info = info);
}
pub(crate) fn checkpoint(epoch: u64, train: f32, validation: f32, path: String) {
    update(|m| {
        m.history.push((epoch, train, validation));
        if m.history.len() > 120 {
            m.history.remove(0);
        }
        m.checkpoint = path;
    });
}
