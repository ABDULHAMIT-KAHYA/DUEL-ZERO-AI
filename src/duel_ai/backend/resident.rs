//! Device-local allocations and an ordered command stream. Immutable tensors
//! share leases; freed buffers can be reused only in later encoded commands.
use std::{
    collections::HashMap,
    sync::{mpsc, Arc, Mutex, Weak},
};
use wgpu::util::DeviceExt;

const TILE: &str = r#"
struct Args { r:u32, c:u32, k:u32, op:u32, x:u32, y:u32, z:u32, w:u32 };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> o:array<f32>;
@group(0) @binding(3) var<uniform> p:Args;
var<workgroup> ta:array<array<f32,16>,16>;
var<workgroup> tb:array<array<f32,16>,16>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) g:vec3<u32>, @builtin(local_invocation_id) l:vec3<u32>){
 var s=0.0;
 for(var t=0u;t<(p.k+15u)/16u;t++){
  let ak=t*16u+l.x; let bk=t*16u+l.y;
  ta[l.y][l.x]=0.0; tb[l.y][l.x]=0.0;
  if(g.y<p.r && ak<p.k){ta[l.y][l.x]=a[g.y*p.k+ak];}
  if(bk<p.k && g.x<p.c){tb[l.y][l.x]=b[bk*p.c+g.x];}
  workgroupBarrier();
  for(var i=0u;i<16u;i++){s+=ta[l.y][i]*tb[i][l.x];}
  workgroupBarrier();
 }
 if(g.y<p.r && g.x<p.c){o[g.y*p.c+g.x]=s;}
}
"#;

// General rank-2 kernels. Reductions preserve the reference loop order.
// Row kernels assign a complete row to one invocation; no floating-point atomics.
const OPS: &str = r#"
struct Args { r:u32, c:u32, k:u32, op:u32, x:u32, y:u32, z:u32, w:u32 };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read> d:array<f32>;
@group(0) @binding(3) var<storage,read> e:array<f32>;
@group(0) @binding(4) var<storage,read_write> o:array<f32>;
@group(0) @binding(5) var<uniform> p:Args;
@group(0) @binding(6) var<storage,read> ids:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3<u32>, @builtin(num_workgroups) groups:vec3<u32>){
 let i=g.x+g.y*groups.x*64u;
 let n=p.r*p.c;
 if(p.op==10u || p.op==11u || p.op==12u || p.op==13u || p.op==17u){
  if(i>=p.r){return;}
  let off=i*p.c;
  if(p.op==10u || p.op==12u){
   var mean=0.0;
   for(var j=0u;j<p.c;j++){mean+=a[off+j];} mean/=f32(p.c);
   var v=0.0; for(var j=0u;j<p.c;j++){let x=a[off+j]-mean;v+=x*x;}
   let inv=1.0/sqrt(v/f32(p.c)+bitcast<f32>(p.x));
   if(p.op==10u){for(var j=0u;j<p.c;j++){o[off+j]=(a[off+j]-mean)*inv;}}
   else{
    var mg=0.0;var dot=0.0;
    for(var j=0u;j<p.c;j++){mg+=b[off+j];dot+=b[off+j]*d[off+j];}
    mg/=f32(p.c);dot/=f32(p.c);
    for(var j=0u;j<p.c;j++){o[off+j]=inv*(b[off+j]-mg-d[off+j]*dot);}
   }
  }else if(p.op==13u){
   var dot=0.0; for(var j=0u;j<p.c;j++){dot+=a[off+j]*b[off+j];}
   for(var j=0u;j<p.c;j++){o[off+j]=a[off+j]*(b[off+j]-dot);}
  }else{
   var mx=bitcast<f32>(0xff800000u); var count=0u;
   for(var j=0u;j<p.c;j++){
    if(p.op==17u || p.x==0u || ids[off+j]!=0u){mx=max(mx,a[off+j]);count++;}
   }
   var sum=0.0;
   if(count>0u && mx!=bitcast<f32>(0xff800000u)){
    for(var j=0u;j<p.c;j++){
     if(p.op==17u || p.x==0u || ids[off+j]!=0u){sum+=exp(a[off+j]-mx);}
    }
   }
   for(var j=0u;j<p.c;j++){
    var v=0.0;
    if(count>0u && mx!=bitcast<f32>(0xff800000u) && (p.op==17u || p.x==0u || ids[off+j]!=0u)){v=exp(a[off+j]-mx)/sum;}
    if(p.op==17u){
     let label=ids[i];
     if(label==p.x){v=0.0;}else{if(j==label){v-=1.0;}v*=bitcast<f32>(p.y);}
    }
    o[off+j]=v;
   }
  }
  return;
 }
 if(p.op==16u){
  if(i!=0u){return;}
  var s=0.0;var count=0u;
  for(var row=0u;row<p.r;row++){
   let label=ids[row];if(label==p.x){continue;}
   let off=row*p.c;var mx=bitcast<f32>(0xff800000u);
   for(var j=0u;j<p.c;j++){mx=max(mx,a[off+j]);}
   var sum=0.0;for(var j=0u;j<p.c;j++){sum+=exp(a[off+j]-mx);}
   s+=log(sum)+mx-a[off+label];count++;
  }
  o[0]=s/f32(count);return;
 }
 if(i>=n){return;}
 let row=i/p.c;let col=i%p.c;
 switch p.op {
  case 0u:{o[i]=a[i]+b[i];}
  case 1u:{o[i]=a[i]*bitcast<f32>(p.x);}
  case 2u:{o[i]=a[col*p.r+row];}
  case 3u:{o[i]=a[i]+b[col];}
  case 4u:{o[i]=a[i]*b[col];}
  case 5u:{var s=0.0;for(var j=0u;j<p.k;j++){s+=a[j*p.c+col];}o[i]=s;}
  case 6u:{o[i]=a[row*p.k+p.x+col];}
  case 7u:{o[i]=max(a[i],0.0);}
  case 8u:{o[i]=select(0.0,b[i],a[i]>0.0);}
  case 9u:{o[i]=a[i]*b[i];}
  case 14u:{o[i]=a[ids[row]*p.c+col];}
  case 15u:{var s=0.0;for(var j=0u;j<p.k;j++){if(ids[j]==row){s+=a[j*p.c+col];}}o[i]=s;}
  case 18u:{var v=0.0;if(col>=p.x && col-p.x<p.k){v=a[row*p.k+col-p.x];}o[i]=v;}
  case 19u:{if(col<p.k){o[i]=a[row*p.k+col];}else{o[i]=b[row*(p.c-p.k)+col-p.k];}}
  case 20u:{
   let j=i%p.k;
   let grad=e[j]*bitcast<f32>(p.x);
   let b1=bitcast<f32>(0x3f666666u);let b2=bitcast<f32>(0x3f7fbe77u);
   let m=b1*b[j]+(1.0-b1)*grad;
   let v=b2*d[j]+(1.0-b2)*grad*grad;
   if(i<p.k){o[i]=a[j]-bitcast<f32>(p.y)*(m/bitcast<f32>(p.z))/(sqrt(v/bitcast<f32>(p.w))+1e-8);}
   else if(i<2u*p.k){o[i]=m;}else{o[i]=v;}
  }
  default:{o[i]=0.0;}
 }
}
"#;
// Integer labels and masks use a u32 view of their uploaded bytes.

type Pool = Mutex<HashMap<u64, Vec<wgpu::Buffer>>>;
struct Lease {
    buffer: Option<wgpu::Buffer>,
    bytes: u64,
    pool: Weak<Pool>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let (Some(pool), Some(buffer)) = (self.pool.upgrade(), self.buffer.take()) {
            let mut pool = pool.lock().unwrap();
            let cached: u64 = pool
                .iter()
                .map(|(size, buffers)| size * buffers.len() as u64)
                .sum();
            if cached.saturating_add(self.bytes) <= 256 * 1024 * 1024 {
                pool.entry(self.bytes).or_default().push(buffer);
            }
        }
    }
}
#[derive(Clone)]
pub(crate) struct Resident {
    pub context: Arc<Context>,
    lease: Arc<Lease>,
    pub len: usize,
}
impl Resident {
    fn buffer(&self) -> &wgpu::Buffer {
        self.lease.buffer.as_ref().unwrap()
    }
}

pub(crate) struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    tiled: wgpu::ComputePipeline,
    ops: wgpu::ComputePipeline,
    pool: Arc<Pool>,
    pending: Mutex<(Option<wgpu::CommandEncoder>, usize)>,
    dummy: wgpu::Buffer,
}
impl Context {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Arc<Self>, String> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = |source: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("DuelZero resident kernel"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let tiled = pipeline(TILE);
        let ops = pipeline(OPS);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(error.to_string());
        }
        let dummy = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &[0; 4],
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(Arc::new(Self {
            device,
            queue,
            tiled,
            ops,
            pool: Arc::new(Mutex::new(HashMap::new())),
            pending: Mutex::new((None, 0)),
            dummy,
        }))
    }
    fn encode(&self, f: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut pending = self.pending.lock().unwrap();
        let encoder = pending
            .0
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        f(encoder);
        pending.1 += 1;
        if pending.1 >= 256 {
            self.submit(&mut pending);
        }
    }
    fn submit(&self, pending: &mut (Option<wgpu::CommandEncoder>, usize)) {
        pending.1 = 0;
        if let Some(encoder) = pending.0.take() {
            self.queue.submit(Some(encoder.finish()));
        }
    }
    pub fn flush(&self) {
        self.submit(&mut self.pending.lock().unwrap());
    }
    fn allocate(self: &Arc<Self>, len: usize) -> Resident {
        let bytes = (len.max(1) as u64)
            .checked_mul(4)
            .expect("GPU buffer overflow");
        let limits = self.device.limits();
        assert!(
            bytes <= limits.max_buffer_size
                && bytes <= limits.max_storage_buffer_binding_size as u64,
            "GPU buffer exceeds device limit"
        );
        let buffer = self
            .pool
            .lock()
            .unwrap()
            .get_mut(&bytes)
            .and_then(Vec::pop)
            .unwrap_or_else(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
        Resident {
            context: self.clone(),
            lease: Arc::new(Lease {
                buffer: Some(buffer),
                bytes,
                pool: Arc::downgrade(&self.pool),
            }),
            len,
        }
    }
    pub fn upload(self: &Arc<Self>, data: &[f32]) -> Resident {
        self.upload_bytes(bytemuck::cast_slice(data))
    }
    pub fn upload_ids(self: &Arc<Self>, data: &[u32]) -> Resident {
        self.upload_bytes(bytemuck::cast_slice(data))
    }
    fn upload_bytes(self: &Arc<Self>, data: &[u8]) -> Resident {
        let result = self.allocate(data.len() / 4);
        if !data.is_empty() {
            // Record the upload in stream order, not queue.write_buffer (which
            // would run before previously encoded uses of a recycled buffer).
            let staging = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: data,
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
            self.encode(|encoder| {
                encoder.copy_buffer_to_buffer(
                    &staging,
                    0,
                    result.buffer(),
                    0,
                    result.len as u64 * 4,
                )
            });
        }
        result
    }
    pub fn read_many(&self, inputs: &[Resident]) -> Vec<Vec<f32>> {
        let staging: Vec<_> = inputs
            .iter()
            .map(|x| {
                assert!(std::ptr::eq(self, x.context.as_ref()));
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: x.len.max(1) as u64 * 4,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if x.len > 0 {
                    self.encode(|enc| {
                        enc.copy_buffer_to_buffer(x.buffer(), 0, &buf, 0, x.len as u64 * 4)
                    });
                }
                buf
            })
            .collect();
        self.flush();
        let receivers: Vec<_> = staging
            .iter()
            .map(|b| {
                let (tx, rx) = mpsc::channel();
                b.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                rx
            })
            .collect();
        let _ = self.device.poll(wgpu::Maintain::Wait);
        staging
            .iter()
            .zip(receivers)
            .zip(inputs)
            .map(|((b, rx), x)| {
                rx.recv()
                    .expect("GPU map callback")
                    .expect("GPU map failed");
                let mapped = b.slice(..).get_mapped_range();
                let data = bytemuck::cast_slice::<u8, f32>(&mapped)[..x.len].to_vec();
                drop(mapped);
                b.unmap();
                data
            })
            .collect()
    }
    pub fn dispatch(
        self: &Arc<Self>,
        op: u32,
        inputs: &[Resident],
        rows: usize,
        cols: usize,
        k: usize,
        extra: [u32; 4],
        len: usize,
    ) -> Resident {
        let out = self.allocate(len);
        let r = u32::try_from(rows).expect("GPU rows");
        let c = u32::try_from(cols).expect("GPU columns");
        let k = u32::try_from(k).expect("GPU dimension");
        assert!(inputs.iter().all(|x| Arc::ptr_eq(&x.context, self)));
        let (pipeline, groups_x, groups_y, params) = if op == 99 {
            (
                &self.tiled,
                c.div_ceil(16),
                r.div_ceil(16),
                [r, c, k, op, 0, 0, 0, 0],
            )
        } else {
            let work = match op {
                10 | 11 | 12 | 13 | 17 => r,
                16 => 1,
                _ => r.checked_mul(c).expect("GPU work overflow"),
            };
            let groups = work.div_ceil(64).max(1);
            let max = self.device.limits().max_compute_workgroups_per_dimension;
            let gx = groups.min(max);
            let gy = groups.div_ceil(gx);
            (
                &self.ops,
                gx,
                gy,
                [r, c, k, op, extra[0], extra[1], extra[2], extra[3]],
            )
        };
        let max = self.device.limits().max_compute_workgroups_per_dimension;
        assert!(
            groups_x <= max && groups_y <= max,
            "GPU dispatch exceeds device limit"
        );
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let count = if op == 99 { 2 } else { 4 };
        let mut entries: Vec<_> = (0..count)
            .map(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: inputs
                    .get(i)
                    .map(Resident::buffer)
                    .unwrap_or(&self.dummy)
                    .as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: count as u32,
            resource: out.buffer().as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: count as u32 + 1,
            resource: uniform.as_entire_binding(),
        });
        if op != 99 {
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: if matches!(op, 11 | 14 | 15 | 16 | 17) {
                    inputs.get(1).map(Resident::buffer).unwrap_or(&self.dummy)
                } else {
                    &self.dummy
                }
                .as_entire_binding(),
            });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        self.encode(|encoder| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shaders_validate_without_gpu() {
        for source in [TILE, OPS] {
            let module = wgpu::naga::front::wgsl::parse_str(source).expect("WGSL parse");
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("WGSL validate");
        }
    }
}
