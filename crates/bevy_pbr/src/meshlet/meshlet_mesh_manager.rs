use crate::meshlet::asset::{BvhNode, MeshletAabb, MeshletCullData};

use super::page_table::{requested, PageTable};
use super::{asset::Meshlet, persistent_buffer::PersistentGpuBuffer, MeshletMesh};
use alloc::sync::Arc;
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
use bevy_math::Vec2;
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_resource::BufferAddress,
    renderer::{RenderDevice, RenderQueue},
};
use core::ops::Range;

type Slice = Range<BufferAddress>;
type Geometry = [Slice; 5];

struct Page {
    range: Range<usize>,
    parents: Vec<usize>,
    geometry: Option<Geometry>,
    idle: u16,
    wanted: bool,
}

struct StreamingMesh {
    source: MeshletMesh,
    bvh: Slice,
    cull: Slice,
    groups: Vec<Page>,
}

fn groups(mesh: &MeshletMesh) -> Vec<Page> {
    let mut groups = Vec::new();
    for node in mesh.bvh.iter() {
        for (bounds, &count) in node.aabbs.iter().zip(&node.child_counts) {
            if count == 0 || count == u8::MAX {
                continue;
            }
            let start = bounds.child_offset as usize;
            groups.push(Page {
                range: start..start + count as usize,
                parents: Vec::new(),
                geometry: None,
                idle: 0,
                wanted: false,
            });
        }
    }
    // The processor emits fine groups before the simplified groups replacing
    // them. A replacement can span several parents, all of which must be ready.
    groups.sort_unstable_by_key(|page| page.range.start);
    for parent in 0..groups.len() {
        for data in &mesh.meshlet_cull_data[groups[parent].range.clone()] {
            if let Some(first) = data.aabb.child_offset.checked_sub(1) {
                let index = groups[..parent]
                    .binary_search_by_key(&(first as usize), |page| page.range.start)
                    .expect("refinement must reference an earlier meshlet group");
                let parents = &mut groups[index].parents;
                if parents.last() != Some(&parent) {
                    parents.push(parent);
                }
            }
        }
    }
    groups
}

// A visible refinement can depend on several independently culled parents.
// Propagate demand from fine to coarse before admitting pages in reverse order.
fn mark_requests(groups: &mut [Page], base: usize, feedback: &[u32]) {
    for page in groups.iter_mut() {
        page.wanted = requested(feedback, base + page.range.start);
    }
    for i in 0..groups.len() {
        let (fine, coarse) = groups.split_at_mut(i + 1);
        if fine[i].wanted {
            for &parent in &fine[i].parents {
                coarse[parent - i - 1].wanted = true;
            }
        }
    }
}

const KEEP_ALIVE: u16 = 120;
const MAX_UPLOADS: usize = 8;

/// Manages uploading [`MeshletMesh`] asset data to the GPU.
#[derive(Resource)]
pub struct MeshletMeshManager {
    pub vertex_positions: PersistentGpuBuffer<Arc<[u32]>>,
    pub vertex_normals: PersistentGpuBuffer<Arc<[u32]>>,
    pub vertex_uvs: PersistentGpuBuffer<Arc<[Vec2]>>,
    pub indices: PersistentGpuBuffer<Arc<[u8]>>,
    pub bvh_nodes: PersistentGpuBuffer<Arc<[BvhNode]>>,
    pub meshlets: PersistentGpuBuffer<Arc<[Meshlet]>>,
    pub meshlet_cull_data: PersistentGpuBuffer<Arc<[MeshletCullData]>>,
    pub(super) pages: PageTable,
    meshes: HashMap<AssetId<MeshletMesh>, StreamingMesh>,
}

pub fn init_meshlet_mesh_manager(mut commands: Commands, render_device: Res<RenderDevice>) {
    commands.insert_resource(MeshletMeshManager {
        vertex_positions: PersistentGpuBuffer::new("meshlet_vertex_positions", &render_device),
        vertex_normals: PersistentGpuBuffer::new("meshlet_vertex_normals", &render_device),
        vertex_uvs: PersistentGpuBuffer::new("meshlet_vertex_uvs", &render_device),
        indices: PersistentGpuBuffer::new("meshlet_indices", &render_device),
        bvh_nodes: PersistentGpuBuffer::new("meshlet_bvh_nodes", &render_device),
        meshlets: PersistentGpuBuffer::new("meshlets", &render_device),
        meshlet_cull_data: PersistentGpuBuffer::new("meshlet_cull_data", &render_device),
        pages: PageTable::default(),
        meshes: HashMap::default(),
    });
}

impl MeshletMeshManager {
    // Returns the index of the root BVH node, as well as the depth of the BVH.
    pub fn queue_upload_if_needed(
        &mut self,
        asset_id: AssetId<MeshletMesh>,
        assets: &mut Assets<MeshletMesh>,
    ) -> (u32, MeshletAabb, u32) {
        if !self.meshes.contains_key(&asset_id) {
            let source = assets
                .remove_untracked(asset_id)
                .expect("Missing meshlet asset");
            let cull = self
                .meshlet_cull_data
                .queue_write(source.meshlet_cull_data.clone(), ());
            let base = cull.start as usize / size_of::<MeshletCullData>();
            let bvh = self.bvh_nodes.queue_write(source.bvh.clone(), base as u32);
            let end = base + source.meshlets.len();
            self.pages
                .entries
                .resize(end.max(self.pages.entries.len()), 0);
            self.pages.invalidate();
            let mut groups = groups(&source);
            for page in &mut groups {
                if page.parents.is_empty() {
                    self.upload(&source, base, page);
                }
            }
            tracing::debug!(
                "Meshlet streaming: {} of {} groups pinned",
                groups.iter().filter(|p| p.parents.is_empty()).count(),
                groups.len()
            );
            self.meshes.insert(
                asset_id,
                StreamingMesh {
                    source,
                    bvh,
                    cull,
                    groups,
                },
            );
        }
        let mesh = &self.meshes[&asset_id];
        (
            (mesh.bvh.start / size_of::<BvhNode>() as u64) as u32,
            mesh.source.aabb,
            mesh.source.bvh_depth,
        )
    }

    fn upload(&mut self, mesh: &MeshletMesh, base: usize, page: &mut Page) {
        let packed = mesh
            .geometry_page(page.range.clone())
            .expect("Invalid meshlet geometry");
        let positions = self
            .vertex_positions
            .queue_write(packed.positions.into(), ());
        let normals = self.vertex_normals.queue_write(packed.normals.into(), ());
        let uvs = self.vertex_uvs.queue_write(packed.uvs.into(), ());
        let indices = self.indices.queue_write(packed.indices.into(), ());
        let descriptors = self.meshlets.queue_write(
            packed.descriptors.into(),
            (positions.start, normals.start, indices.start),
        );
        let first = descriptors.start as usize / size_of::<Meshlet>();
        for (i, logical) in page.range.clone().enumerate() {
            self.pages.entries[base + logical] = (first + i + 1) as u32;
        }
        page.geometry = Some([positions, normals, uvs, indices, descriptors]);
        page.idle = 0;
    }

    fn release(&mut self, base: usize, page: &mut Page) {
        if let Some([positions, normals, uvs, indices, descriptors]) = page.geometry.take() {
            self.pages.entries[base + page.range.start..base + page.range.end].fill(0);
            self.vertex_positions.mark_slice_unused(positions);
            self.vertex_normals.mark_slice_unused(normals);
            self.vertex_uvs.mark_slice_unused(uvs);
            self.indices.mark_slice_unused(indices);
            self.meshlets.mark_slice_unused(descriptors);
        }
    }

    fn stream(&mut self, feedback: &[u32]) {
        let mut meshes = core::mem::take(&mut self.meshes);
        let mut uploaded = 0;
        let mut evicted = 0;
        for mesh in meshes.values_mut() {
            let base = mesh.cull.start as usize / size_of::<MeshletCullData>();
            mark_requests(&mut mesh.groups, base, feedback);
            for i in (0..mesh.groups.len()).rev() {
                let page = &mesh.groups[i];
                if page.parents.is_empty() {
                    continue;
                }
                let ready = page
                    .parents
                    .iter()
                    .all(|&index| mesh.groups[index].geometry.is_some());
                let requested = page.wanted;
                let page = &mut mesh.groups[i];
                if requested {
                    page.idle = 0;
                } else {
                    page.idle = page.idle.saturating_add(1);
                }
                if page.geometry.is_some() {
                    if !ready || page.idle >= KEEP_ALIVE {
                        self.release(base, page);
                        evicted += 1;
                    }
                } else if ready && requested && uploaded < MAX_UPLOADS {
                    self.upload(&mesh.source, base, page);
                    uploaded += 1;
                }
            }
        }
        self.meshes = meshes;
        if uploaded + evicted > 0 {
            self.pages.dirty = true;
            tracing::debug!("GPU meshlet requests: uploaded {uploaded} groups, evicted {evicted}");
        }
    }

    pub fn remove(&mut self, asset_id: &AssetId<MeshletMesh>) {
        if let Some(mut mesh) = self.meshes.remove(asset_id) {
            self.pages.invalidate();
            let base = mesh.cull.start as usize / size_of::<MeshletCullData>();
            for page in &mut mesh.groups {
                self.release(base, page);
            }
            self.bvh_nodes.mark_slice_unused(mesh.bvh);
            self.meshlet_cull_data.mark_slice_unused(mesh.cull);
        }
    }
}

/// Upload all newly queued [`MeshletMesh`] asset data to the GPU.
pub fn perform_pending_meshlet_mesh_writes(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    render_queue: Res<RenderQueue>,
    render_device: Res<RenderDevice>,
) {
    if let Some(feedback) = meshlet_mesh_manager
        .pages
        .feedback(&render_device, &render_queue)
    {
        meshlet_mesh_manager.stream(&feedback);
    }
    meshlet_mesh_manager
        .pages
        .publish(&render_device, &render_queue);
    meshlet_mesh_manager
        .vertex_positions
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .vertex_normals
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .vertex_uvs
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .indices
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .bvh_nodes
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .meshlets
        .perform_writes(&render_queue, &render_device);
    meshlet_mesh_manager
        .meshlet_cull_data
        .perform_writes(&render_queue, &render_device);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_keeps_all_replacement_groups_alive_across_word_boundaries() {
        let mut pages = [vec![1, 2], vec![3], vec![3], vec![]]
            .into_iter()
            .enumerate()
            .map(|(i, parents)| Page {
                range: i..i + 1,
                parents,
                geometry: None,
                idle: 0,
                wanted: false,
            })
            .collect::<Vec<_>>();
        mark_requests(&mut pages, 31, &[0, 1 << 31]);
        assert!(pages.iter().all(|page| page.wanted));
        mark_requests(&mut pages, 31, &[1, 0]);
        assert_eq!(
            pages.iter().map(|page| page.wanted).collect::<Vec<_>>(),
            [false, true, false, true]
        );
        mark_requests(&mut pages, 31, &[0, 0]);
        assert!(pages.iter().all(|page| !page.wanted));
    }
}
