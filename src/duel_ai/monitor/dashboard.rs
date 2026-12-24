//! Live alternate-screen dashboard; plain summaries for redirected output.
use super::{cpu::Cpu, gpu, io, memory::Memory, metrics::Metrics, progress as p};
use crossterm::{
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Sparkline},
    Terminal,
};
use std::{
    io::{self as std_io, IsTerminal},
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant},
};
use sysinfo::{get_current_pid, ProcessesToUpdate, System};
#[derive(Clone, Copy)]
pub(crate) enum End {
    Complete,
    Interrupted,
}
struct Screen(Option<Terminal<CrosstermBackend<std_io::Stderr>>>);
impl Screen {
    fn new() -> Self {
        if !std_io::stderr().is_terminal() {
            return Self(None);
        }
        let Ok(mut terminal) = Terminal::new(CrosstermBackend::new(std_io::stderr())) else {
            return Self(None);
        };
        if execute!(terminal.backend_mut(), EnterAlternateScreen).is_err() {
            return Self(None);
        }
        let _ = terminal.clear();
        Self(Some(terminal))
    }
    fn draw(
        &mut self,
        m: &Metrics,
        cpu: Cpu,
        memory: Memory,
        disk: io::Io,
        devices: &[gpu::Gpu],
        end: Option<End>,
    ) {
        let status = match end {
            Some(End::Complete) => "COMPLETE",
            Some(End::Interrupted) => "STOPPED",
            None => "RUNNING",
        };
        let loss = |v: Option<f32>| v.map(|x| format!("{x:.5}")).unwrap_or_else(|| "--".into());
        let summary = format!(
            "DuelZero {status} | epoch {} | {} | train {} | validation {} | {}",
            m.absolute_epoch,
            p::bar(m.done, m.total, 12),
            loss(m.train_loss),
            loss(m.validation_loss),
            p::duration(m.started.elapsed())
        );
        if let Some(t) = self.0.as_mut() {
            let result = t.draw(|f| {
                let areas = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(4),
                        Constraint::Min(6),
                        Constraint::Length(5),
                        Constraint::Length(2),
                    ])
                    .split(f.area());
                f.render_widget(
                    Paragraph::new(vec![
                        Line::styled(
                            format!("DUELZERO AI | {status}"),
                            Style::default().fg(Color::Cyan),
                        ),
                        Line::raw(m.model_info.clone()),
                    ])
                    .block(Block::default().borders(Borders::ALL)),
                    areas[0],
                );
                let panels = Layout::default()
                    .direction(if f.area().width >= 100 {
                        Direction::Horizontal
                    } else {
                        Direction::Vertical
                    })
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(areas[1]);
                let rate = m
                    .epoch_started
                    .map(|t| m.epoch_tokens as f64 / t.elapsed().as_secs_f64().max(0.001))
                    .unwrap_or(0.0);
                let progress = vec![
                    Line::raw(m.phase),
                    colored(
                        format!("Stage  {}", p::bar(m.done, m.total, 12)),
                        Color::Cyan,
                    ),
                    colored(
                        format!("Epochs {}", p::bar(m.saved, m.epochs, 12)),
                        Color::Green,
                    ),
                    Line::raw(format!(
                        "Model epoch {} | batch {}/{}",
                        m.absolute_epoch, m.batch, m.batches
                    )),
                    Line::raw(format!(
                        "Elapsed {} | stage ETA {}",
                        p::duration(m.started.elapsed()),
                        p::eta(m.done, m.total, m.phase_started.elapsed())
                    )),
                    colored(
                        format!(
                            "Train {} | batch {}",
                            loss(m.train_loss),
                            loss(m.batch_loss)
                        ),
                        Color::Green,
                    ),
                    colored(
                        format!("Validation {}", loss(m.validation_loss)),
                        Color::Yellow,
                    ),
                    Line::raw(format!("{rate:.0} tokens/s | steps {}", m.steps)),
                    Line::raw(format!(
                        "Session tokens {} | LR {}",
                        m.session_tokens,
                        loss(m.learning_rate)
                    )),
                ];
                f.render_widget(
                    Paragraph::new(progress)
                        .block(Block::default().title(" Training ").borders(Borders::ALL)),
                    panels[0],
                );
                let mut hardware = vec![
                    colored(
                        format!(
                            "CPU system {} | process {}",
                            p::percent(cpu.system_percent),
                            p::percent(cpu.process_percent)
                        ),
                        Color::Cyan,
                    ),
                    Line::raw(format!(
                        "RAM {} / {}",
                        p::mib(memory.used),
                        p::mib(memory.total)
                    )),
                    Line::raw(format!("Process RSS {}", p::mib(memory.resident))),
                ];
                if devices.is_empty() {
                    hardware.push(Line::raw("GPU telemetry unavailable"));
                }
                for d in devices {
                    hardware.push(colored(
                        format!("{} | {}", d.name, p::percent(d.utilization)),
                        Color::Green,
                    ));
                    hardware.push(Line::raw(format!(
                        "VRAM {} / {}",
                        p::mib(d.used_mib.and_then(|n| n.checked_mul(1048576))),
                        p::mib(d.total_mib.and_then(|n| n.checked_mul(1048576)))
                    )));
                }
                hardware.push(Line::raw(format!(
                    "Read {} | {}",
                    p::bytes(disk.read),
                    p::rate(disk.read_rate)
                )));
                hardware.push(Line::raw(format!(
                    "Write {} | {}",
                    p::bytes(disk.written),
                    p::rate(disk.write_rate)
                )));
                f.render_widget(
                    Paragraph::new(hardware).block(
                        Block::default()
                            .title(" Hardware / I/O ")
                            .borders(Borders::ALL),
                    ),
                    panels[1],
                );
                let graphs = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .split(areas[2]);
                let train: Vec<u64> = m
                    .history
                    .iter()
                    .map(|x| (x.1.max(0.0) * 1_000_000.0) as u64)
                    .collect();
                let valid: Vec<u64> = m
                    .history
                    .iter()
                    .map(|x| (x.2.max(0.0) * 1_000_000.0) as u64)
                    .collect();
                f.render_widget(
                    Sparkline::default()
                        .block(
                            Block::default()
                                .title(" Train loss / saved epochs ")
                                .borders(Borders::ALL),
                        )
                        .data(&train)
                        .style(Style::default().fg(Color::Green)),
                    graphs[0],
                );
                f.render_widget(
                    Sparkline::default()
                        .block(
                            Block::default()
                                .title(" Validation loss / saved epochs ")
                                .borders(Borders::ALL),
                        )
                        .data(&valid)
                        .style(Style::default().fg(Color::Yellow)),
                    graphs[1],
                );
                f.render_widget(
                    Paragraph::new(format!("Last checkpoint: {}", m.checkpoint)),
                    areas[3],
                );
            });
            if result.is_err() || end.is_some() {
                self.restore();
                eprintln!(
                    "{summary}\n{}\nLast checkpoint: {}",
                    m.model_info, m.checkpoint
                );
            }
        } else {
            eprintln!("{summary}\n{}", m.model_info);
        }
    }
    fn restore(&mut self) {
        if let Some(mut t) = self.0.take() {
            let _ = execute!(t.backend_mut(), LeaveAlternateScreen);
            let _ = t.show_cursor();
        }
    }
}
impl Drop for Screen {
    fn drop(&mut self) {
        self.restore();
    }
}
fn colored(value: String, color: Color) -> Line<'static> {
    Line::from(Span::styled(value, Style::default().fg(color)))
}
pub(crate) fn run(shared: Arc<Mutex<Metrics>>, stop: mpsc::Receiver<End>) {
    let mut screen = Screen::new();
    let mut system = System::new();
    let pid = get_current_pid().ok();
    let mut io_sampler = io::Sampler::default();
    let mut devices = Vec::new();
    let mut last_gpu = None::<Instant>;
    let mut last_cpu = None::<Instant>;
    let mut cpu = Cpu::default();
    let mut memory = Memory::default();
    let mut disk = io::Io::default();
    // First display immediately, then periodically; shutdown wakes the thread.
    loop {
        let now = Instant::now();
        let refresh =
            last_cpu.is_none_or(|t| now.duration_since(t) >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);
        if refresh {
            system.refresh_cpu_usage();
            system.refresh_memory();
            if let Some(pid) = pid {
                system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
            }
            let process = pid.and_then(|p| system.process(p));
            cpu = Cpu::sample(&system, process, last_cpu.is_some());
            memory = Memory::sample(&system, process);
            disk = io_sampler.sample(process);
            last_cpu = Some(now);
        }
        if last_gpu.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            devices = gpu::sample();
            last_gpu = Some(Instant::now());
        }
        let end = match stop.try_recv() {
            Ok(end) => Some(end),
            Err(mpsc::TryRecvError::Disconnected) => Some(End::Interrupted),
            Err(mpsc::TryRecvError::Empty) => None,
        };
        if let Ok(m) = shared.lock().map(|m| m.clone()) {
            screen.draw(&m, cpu, memory, disk, &devices, end);
        }
        if end.is_some() {
            break;
        }
        match stop.recv_timeout(Duration::from_secs(1)) {
            Ok(end) => {
                // Refresh totals once more, even if the session was very short.
                system.refresh_memory();
                if let Some(pid) = pid {
                    system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
                }
                let process = pid.and_then(|p| system.process(p));
                memory = Memory::sample(&system, process);
                disk = io_sampler.sample(process);
                if let Ok(m) = shared.lock().map(|m| m.clone()) {
                    screen.draw(&m, cpu, memory, disk, &devices, Some(end));
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}
