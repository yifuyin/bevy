use alloc::sync::Arc;
use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode,
    },
    renderer::{RenderDevice, RenderQueue},
};
use std::sync::atomic::{AtomicU8, Ordering};

pub(super) fn requested(words: &[u32], index: usize) -> bool {
    words[words.len() - 1 - index / 32] & (1 << (index % 32)) != 0
}

/// One-based physical descriptor indices grow from the start of the buffer.
/// GPU demand bits grow backwards from the end. Only those bits are read back.
#[derive(Default)]
pub(super) struct PageTable {
    pub entries: Vec<u32>,
    gpu: Option<Buffer>,
    staging: Option<Buffer>,
    pending: Option<Arc<AtomicU8>>,
    invalidated: bool,
    pub dirty: bool,
}

impl PageTable {
    pub fn binding(&self) -> BindingResource<'_> {
        self.gpu.as_ref().unwrap().as_entire_binding()
    }

    pub fn invalidate(&mut self) {
        self.invalidated = true;
        self.dirty = true;
    }

    /// Copy the previous draw's requests before publishing any new mappings.
    /// A slow GPU simply accumulates demand until the staging buffer is free.
    pub fn feedback(&mut self, device: &RenderDevice, queue: &RenderQueue) -> Option<Vec<u32>> {
        let mut result = None;
        if let Some(status) = &self.pending {
            match status.load(Ordering::Acquire) {
                0 => return None,
                1 => {
                    let staging = self.staging.as_ref().unwrap();
                    if !self.invalidated
                        && let Ok(bytes) = staging.slice(..).get_mapped_range()
                    {
                        result = Some(bytemuck::cast_slice(&bytes).to_vec());
                    }
                    staging.unmap();
                }
                _ => tracing::warn!("Meshlet request readback failed, retrying"),
            }
            self.pending = None;
        }
        if self.invalidated || self.entries.is_empty() {
            // Slot reuse must never carry old demand into a replacement asset.
            if let Some(gpu) = &self.gpu {
                let bytes = self.entries.len().div_ceil(32) * 4;
                if bytes > 0 && gpu.size() >= bytes as u64 {
                    queue.write_buffer(gpu, gpu.size() - bytes as u64, &vec![0; bytes]);
                }
            }
            self.invalidated = false;
            return result;
        }
        let gpu = self.gpu.as_ref()?;
        let size = self.entries.len().div_ceil(32) as u64 * 4;
        let offset = gpu.size() - size;
        if self
            .staging
            .as_ref()
            .is_none_or(|buffer| buffer.size() != size)
        {
            self.staging = Some(device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_request_readback"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let staging = self.staging.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(gpu, offset, staging, 0, size);
        encoder.clear_buffer(gpu, offset, Some(size));
        queue.submit([encoder.finish()]);
        let status = Arc::new(AtomicU8::new(0));
        self.pending = Some(status.clone());
        device.map_buffer(&staging.slice(..), MapMode::Read, move |mapped| {
            status.store(if mapped.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        result
    }

    pub fn publish(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        if !self.dirty || self.entries.is_empty() {
            return;
        }
        let bytes = bytemuck::cast_slice(&self.entries);
        let size = bytes.len() as u64 + self.entries.len().div_ceil(32) as u64 * 4;
        if self.gpu.as_ref().is_none_or(|buffer| buffer.size() < size) {
            self.gpu = Some(device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_page_table"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        queue.write_buffer(self.gpu.as_ref().unwrap(), 0, bytes);
        self.dirty = false;
    }
}
