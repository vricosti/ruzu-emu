// SPDX-FileCopyrightText: 2025 ruzu contributors
// SPDX-License-Identifier: GPL-3.0-or-later

//! Port of `video_core/buffer_cache/buffer_cache.h` and `buffer_cache.cpp`
//!
//! Concrete buffer cache implementation. This file contains the method bodies
//! for the `BufferCache<P>` template class.
//!
//! The C++ version splits the template definition across `buffer_cache_base.h`
//! (class declaration) and `buffer_cache.h` (template method implementations),
//! plus `buffer_cache.cpp` (explicit template instantiation and profiling macros).
//! Rust keeps the private `BufferCache` storage beside these implementations:
//! placing the struct in the sibling `buffer_cache_base` module would require
//! exposing every private field across modules. Public declarations and shared
//! runtime contracts remain in `buffer_cache_base.rs`.

use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use common::div_ceil::div_ceil;
use common::lru_cache::LeastRecentlyUsedCache;
use common::range_sets::{OverlapRangeSet, RangeSet};
use common::slot_vector::{SlotId, SlotVector};
use common::types::VAddr;
use smallvec::SmallVec;

use crate::control::channel_state::ChannelState;
use crate::control::channel_state_cache::ChannelSetupCaches;
use crate::delayed_destruction_ring::DelayedDestructionRing;
use crate::engines::draw_manager::Maxwell3DAccess;
use crate::engines::kepler_compute::KeplerCompute;
use crate::engines::maxwell_3d::Maxwell3D;
use crate::host1x::gpu_device_memory_manager::AS_BITS;
use crate::rasterizer_download_area::{DownloadLanding, G_READ_DOWNLOADS};
use crate::surface::PixelFormat;

use super::buffer_cache_base::*;
use super::memory_tracker_base::MemoryTrackerBase;
use super::read_trap_tracker::ReadTrapTracker;
use super::virtual_range_cache::{VirtualRangeCache, VirtualSegments};
use super::word_manager::DeviceTracker;

// ---------------------------------------------------------------------------
// Cache-level constants (from BufferCache<P> private section)
// ---------------------------------------------------------------------------

/// Page size for caching purposes (unrelated to CPU page size).
const CACHING_PAGEBITS: u32 = 16;

/// Caching page size in bytes.
const CACHING_PAGESIZE: u64 = 1u64 << CACHING_PAGEBITS;

/// Default expected device memory threshold (512 MiB).
const DEFAULT_EXPECTED_MEMORY: u64 = 512 * 1024 * 1024;

/// Default critical device memory threshold (1 GiB).
const DEFAULT_CRITICAL_MEMORY: u64 = 1024 * 1024 * 1024;

/// Target memory threshold (4 GiB).
const TARGET_THRESHOLD: u64 = 4 * 1024 * 1024 * 1024;

/// Debug flag: when true, GPU->CPU downloads are disabled.
///
/// Eden declares this flag but does not consume it. Keep the declaration for
/// source parity; using it would incorrectly disable synchronous downloads.
#[allow(dead_code)]
const DISABLE_DOWNLOADS: bool = true;

/// Number of page-table entries: covers 2^36 bytes / CACHING_PAGESIZE.
const PAGE_TABLE_SIZE: usize = (1u64 << 36) as usize >> CACHING_PAGEBITS;

/// Stream score threshold above which a buffer region is treated as a stream buffer.
const STREAM_LEAP_THRESHOLD: i32 = 16;

/// Device page size (4 KiB). Matches `Core::DEVICE_PAGESIZE` upstream.
const DEVICE_PAGESIZE: u64 = 4096;

// ---------------------------------------------------------------------------
// BufferCache<P>
// ---------------------------------------------------------------------------

/// Key of Lichii's thread-local storage binding cache (`CachedBinding`, buffer_cache.h:4276-4284).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct StorageBindingKey {
    owner: u64,
    gpu_addr: u64,
    next_qword: u64,
    serial: u64,
    alignment: u32,
    flags: u32,
}

/// Lichii: 512 sets of 4 ways, most recent first.
const STORAGE_BINDING_CACHE_SETS: usize = 512;
const STORAGE_BINDING_CACHE_WAYS: usize = 4;
type StorageBindingSet = [Option<(StorageBindingKey, Binding)>; STORAGE_BINDING_CACHE_WAYS];

thread_local! {
    static STORAGE_BINDING_CACHE: std::cell::RefCell<Vec<StorageBindingSet>> =
        std::cell::RefCell::new(vec![[None; STORAGE_BINDING_CACHE_WAYS]; STORAGE_BINDING_CACHE_SETS]);
}

fn storage_binding_cache_set(key: &StorageBindingKey) -> usize {
    ((key.gpu_addr ^ key.next_qword ^ u64::from(key.flags)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55)
        as usize
}

fn storage_binding_cache_lookup(key: &StorageBindingKey) -> Option<Binding> {
    STORAGE_BINDING_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let set = &mut cache[storage_binding_cache_set(key)];
        let way = set.iter().position(|entry| entry.is_some_and(|(cached, _)| cached == *key))?;
        let hit = set[way].expect("found above").1;
        set[..=way].rotate_right(1);
        Some(hit)
    })
}

fn storage_binding_cache_store(key: StorageBindingKey, binding: Binding) {
    STORAGE_BINDING_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let set = &mut cache[storage_binding_cache_set(&key)];
        set.rotate_right(1);
        set[0] = Some((key, binding));
    });
}

/// The main buffer cache.
///
/// Corresponds to the C++ `BufferCache<P>` template. The generic parameter
/// `P` is the backend policy (see `BufferCacheParams` trait).
/// Where `BufferCache::nx2_read_list_copy` found a command list's words.
/// Lichii `BufferCache::Nx2ListRead` (commit 8f1435f8db, buffer_cache_base.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nx2ListRead {
    Unknown,
    Copied,
    Synced,
}

/// A command list page (`nx2_copy_list_pages`): the GPU writes noted to it
/// and the last copy. Lichii `BufferCache::Nx2ListPage` (commit 8f1435f8db,
/// buffer_cache_base.h).
struct Nx2ListPage<A> {
    /// GPU writes noted to the page.
    writes: u64,
    /// `writes` when the copy was made: the copy is current while equal.
    copy_writes: u64,
    /// GPU tick that completes the copy.
    copy_tick: u64,
    /// `writes` when the front last flushed the page: guest memory holds it while equal.
    synced_writes: u64,
    /// Bytes of the page the copy holds (a buffer can end inside it).
    copy_begin: u32,
    copy_end: u32,
    /// Written outside a compute dispatch or a DMA copy (a draw's storage
    /// writes) at least once: the front can't tell from what it sent whether
    /// such a write is still queued, so the page's lists always drain the
    /// split instead of reading a copy.
    draw_written: bool,
    copy: Option<A>,
}

impl<A> Default for Nx2ListPage<A> {
    fn default() -> Self {
        Self { writes: 0, copy_writes: 0, copy_tick: 0, synced_writes: u64::MAX, copy_begin: 0,
            copy_end: 0, draw_written: false, copy: None }
    }
}

pub struct BufferCache<P: BufferCacheParams, DT: DeviceTracker> {
    /// Recursive mutex for external synchronization: Lichii `Common::SpinRecursiveMutex`
    /// (buffer_cache_base.h; Eden: `std::recursive_mutex`).
    pub mutex: Arc<common::spin_recursive_mutex::SpinRecursiveMutex>,

    // -- Channel state (upstream inherits from ChannelSetupCaches) --
    pub channel_caches: ChannelSetupCaches<BufferCacheChannelInfo>,

    // -- Backend runtime --
    /// The backend runtime that performs actual GPU operations (bind, copy, clear, etc.).
    ///
    /// Upstream: `Runtime& runtime` — stored as a non-owning reference.
    pub(crate) runtime: P::Runtime,
    pub(crate) any_buffer_uploaded: bool,

    // -- GPU memory --
    /// GPU virtual address translation and memory reads.
    ///
    /// Upstream: `Tegra::MemoryManager* gpu_memory` — set per-channel.
    gpu_memory: Option<Box<dyn GpuMemoryAccess>>,

    // -- Device memory --
    /// Guest physical (CPU) memory access.
    ///
    /// Upstream: `Tegra::MaxwellDeviceMemoryManager& device_memory`.
    device_memory: Option<Box<dyn DeviceMemoryAccess>>,

    // -- Draw indirect state --
    /// Current draw indirect parameters.
    ///
    /// Upstream: `const Tegra::Engines::DrawManager::IndirectParams* current_draw_indirect`
    current_draw_indirect: Option<DrawIndirectParams>,

    // -- Slot storage --
    slot_buffers: SlotVector<P::Buffer>,

    // -- Page table: maps device page -> BufferId --
    // Rust boxes the fixed array so constructing/moving BufferCache does not
    // place Eden's multi-megabyte member on the host stack.
    page_table: Box<[BufferId; PAGE_TABLE_SIZE]>,

    // -- Vertex buffer slots --
    // Upstream: enabled_vertex_buffers_mask, vertex_buffers_serial, v_buffer.
    enabled_vertex_buffers_mask: u32,
    vertex_buffers_serial: u64,
    v_buffer: [Binding; 32],

    /// Reusable upload descriptors.
    ///
    /// Upstream: `boost::container::small_vector<BufferCopy, 4> upload_copies`.
    upload_copies: SmallVec<[BufferCopy; 4]>,

    // -- Memory tracker --
    memory_tracker: MemoryTrackerBase<DT>,

    // -- GPU-modified range tracking --
    uncommitted_gpu_modified_ranges: RangeSet,
    read_trapped_ranges: ReadTrapTracker,
    gpu_modified_ranges: RangeSet,
    committed_gpu_modified_ranges: VecDeque<RangeSet>,

    // -- Async buffer downloads --
    async_buffers: VecDeque<Option<P::AsyncBuffer>>,
    pending_downloads: VecDeque<SmallVec<[BufferCopy; 4]>>,

    // -- Async buffers death ring --
    /// Staging buffers that are pending deferred free.
    ///
    /// Upstream: `std::deque<Async_Buffer> async_buffers_death_ring`
    async_buffers_death_ring: VecDeque<P::AsyncBuffer>,

    // -- Async download range tracking --
    /// Tracks ranges with pending async downloads.
    ///
    /// Upstream: `Common::OverlapRangeSet<DAddr> async_downloads`
    async_downloads: OverlapRangeSet,

    // -- Async read-back (Lichii buffer_cache_base.h:1026, 1135-1149) --
    /// Where the CPU writes into GPU-written memory that were collected but
    /// not applied yet come from: downloads must not write the GPU's older
    /// copy over them. Lichii `pending_cpu_writes`.
    pending_cpu_writes: Option<PendingCpuWrites>,
    /// Oldest first, and written to guest memory in that order: none lands
    /// over newer bytes. Lichii `read_downloads`.
    read_downloads: VecDeque<ReadDownload<P::AsyncBuffer>>,
    /// All the read downloads' clean_ranges (they don't overlap): GPU-modified
    /// bytes already on their way, which later reads wait for rather than
    /// download again. Lichii `read_download_ranges`.
    read_download_ranges: RangeSet,
    /// Read downloads recorded so far, and the GPU-side writes published by
    /// `supersede_read_downloads` with the count when each was made.
    /// ruzu-specific (DIFF.md 2026-11-15).
    read_download_sequence: std::sync::atomic::AtomicU64,
    superseding_writes: std::sync::Mutex<Vec<(VAddr, u64, u64)>>,
    /// The areas guest CPU reads found GPU-written on Switch 2 titles: the
    /// guest soon reads them again, so the next download takes their
    /// GPU-modified bytes too. Lichii `cpu_read_ranges` and
    /// `download_cpu_read_ranges` (buffer_cache_base.h:1014-1015).
    cpu_read_ranges: RangeSet,
    download_cpu_read_ranges: bool,
    /// Pages the guest CPU reads GPU writes from, sorted by page (Lichii
    /// `read_back_pages`, buffer_cache_base.h:1138-1165).
    read_back_pages: Vec<ReadBackPage>,
    /// The first and last page of read_back_pages (`may_be_read_back_page`),
    /// set under `mutex`.
    read_back_first: std::sync::atomic::AtomicU64,
    read_back_last: std::sync::atomic::AtomicU64,
    /// `note_report_pending`'s results not yet written, oldest first.
    pending_reports: Vec<PendingReport>,
    /// Pages to download once the work writing them is recorded.
    early_pages: SmallVec<[VAddr; 8]>,
    read_back_reads: u64,
    early_bytes_this_frame: u64,
    pending_early_downloads: u32,
    early_landing_checks: u32,

    // -- Immediate buffer --
    immediate_buffer_alloc: Vec<u8>,

    // -- LRU / GC state --
    /// LRU cache tracking buffer access order for garbage collection.
    ///
    /// Upstream: `Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache`
    /// where `LRUItemParams::ObjectType = BufferId` and `LRUItemParams::TickType = u64`.
    lru_cache: LeastRecentlyUsedCache<BufferId, u64>,
    /// Upstream `virtual_ranges` / `graphics_segments` / `compute_segments`
    /// (multi-range storage buffers, Eden a538cd9aff).
    virtual_ranges: VirtualRangeCache,
    graphics_segments: Vec<MultiRangeSegment>,
    compute_segments: Vec<MultiRangeSegment>,

    /// Deferred destruction ring for buffers removed from the cache.
    ///
    /// Upstream: `DelayedDestructionRing<Buffer, 8> delayed_destruction_ring`
    delayed_destruction_ring: DelayedDestructionRing<P::Buffer, 8>,

    frame_tick: u64,
    total_used_memory: u64,
    minimum_memory: u64,
    critical_memory: u64,
    inline_buffer_id: BufferId,

    // -- Scratch buffer --
    tmp_buffer: Vec<u8>,

    // -- Switch 2 GPU-written command lists (Lichii commit 8f1435f8db) --
    /// Lichii `nx2_list_mutex` + `nx2_list_pages`: the split's front reads the
    /// copies (`nx2_read_list_copy`, `&self`) under this lock alone.
    nx2_list_pages: std::sync::Mutex<std::collections::HashMap<VAddr, Nx2ListPage<P::AsyncBuffer>>>,
    /// Copies replaced while the GPU may still write them: freed once it is past their tick.
    nx2_retired_list_copies: Vec<(u64, P::AsyncBuffer)>,
    nx2_list_copy_requests: SmallVec<[(BufferId, VAddr); 8]>,
    nx2_collect_list_copies: bool,

    /// Marker for the params type.
    _params: std::marker::PhantomData<P>,
}

impl<P: BufferCacheParams, DT: DeviceTracker> BufferCache<P, DT> {
    /// Create a new buffer cache.
    pub fn new(device_tracker: &DT, mut runtime: P::Runtime) -> Self {
        let mut slot_buffers = SlotVector::new();
        // Ensure the first slot is used for the null buffer
        let _null_id = slot_buffers.insert(P::Buffer::null(
            &mut runtime,
            super::buffer_base::NullBufferParams,
        ));
        let (minimum_memory, critical_memory) = if runtime.can_report_memory_usage() {
            let device_local_memory = runtime.get_device_local_memory() as i64;
            let min_spacing_expected = device_local_memory - 1024 * 1024 * 1024;
            let min_spacing_critical = device_local_memory - 512 * 1024 * 1024;
            let mem_threshold = device_local_memory.min(TARGET_THRESHOLD as i64);
            let min_vacancy_expected = (6 * mem_threshold) / 10;
            let min_vacancy_critical = (2 * mem_threshold) / 10;
            (
                (device_local_memory - min_vacancy_expected)
                    .min(min_spacing_expected)
                    .max(DEFAULT_EXPECTED_MEMORY as i64) as u64,
                (device_local_memory - min_vacancy_critical)
                    .min(min_spacing_critical)
                    .max(DEFAULT_CRITICAL_MEMORY as i64) as u64,
            )
        } else {
            (DEFAULT_EXPECTED_MEMORY, DEFAULT_CRITICAL_MEMORY)
        };

        Self {
            mutex: Arc::new(common::spin_recursive_mutex::SpinRecursiveMutex::new()),
            channel_caches: ChannelSetupCaches::new(),
            runtime,
            any_buffer_uploaded: false,
            gpu_memory: None,
            device_memory: None,
            current_draw_indirect: None,
            slot_buffers,
            page_table: vec![SlotId::invalid(); PAGE_TABLE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("buffer-cache page table has its fixed upstream size"),
            enabled_vertex_buffers_mask: 0,
            vertex_buffers_serial: 0,
            v_buffer: [NULL_BINDING; 32],
            upload_copies: SmallVec::new(),
            memory_tracker: MemoryTrackerBase::new(device_tracker),
            uncommitted_gpu_modified_ranges: RangeSet::new(),
            read_trapped_ranges: ReadTrapTracker::default(),
            gpu_modified_ranges: RangeSet::new(),
            committed_gpu_modified_ranges: VecDeque::new(),
            lru_cache: LeastRecentlyUsedCache::new(),
            virtual_ranges: VirtualRangeCache::new(),
            graphics_segments: Vec::new(),
            compute_segments: Vec::new(),
            delayed_destruction_ring: DelayedDestructionRing::new(),
            async_buffers: VecDeque::new(),
            pending_downloads: VecDeque::new(),
            async_buffers_death_ring: VecDeque::new(),
            async_downloads: OverlapRangeSet::new(),
            pending_cpu_writes: None,
            read_downloads: VecDeque::new(),
            read_download_ranges: RangeSet::new(),
            read_download_sequence: std::sync::atomic::AtomicU64::new(0),
            superseding_writes: std::sync::Mutex::new(Vec::new()),
            cpu_read_ranges: RangeSet::new(),
            download_cpu_read_ranges: false,
            read_back_pages: Vec::new(),
            read_back_first: std::sync::atomic::AtomicU64::new(!0),
            read_back_last: std::sync::atomic::AtomicU64::new(0),
            pending_reports: Vec::new(),
            early_pages: SmallVec::new(),
            read_back_reads: 0,
            early_bytes_this_frame: 0,
            pending_early_downloads: 0,
            early_landing_checks: 0,
            immediate_buffer_alloc: Vec::new(),
            frame_tick: 0,
            total_used_memory: 0,
            minimum_memory,
            critical_memory,
            inline_buffer_id: NULL_BUFFER_ID,
            tmp_buffer: Vec::new(),
            nx2_list_pages: std::sync::Mutex::new(std::collections::HashMap::new()),
            nx2_retired_list_copies: Vec::new(),
            nx2_list_copy_requests: SmallVec::new(),
            nx2_collect_list_copies: false,
            _params: std::marker::PhantomData,
        }
    }

    /// Set OpenGL texture/image-buffer output arrays.
    ///
    /// Upstream: `BufferCacheRuntime::SetImagePointers`.
    pub fn set_image_pointers(&mut self, texture_handles: *mut u32, image_handles: *mut u32) {
        self.runtime
            .set_image_pointers(texture_handles, image_handles);
    }

    /// Port of OpenGL `BufferCacheRuntime::BindTransformFeedbackObject`.
    pub fn bind_transform_feedback_object(&mut self, tfb_object_addr: u64) {
        self.runtime.bind_transform_feedback_object(tfb_object_addr);
    }

    /// Port of OpenGL `BufferCacheRuntime::GetTransformFeedbackObject`.
    pub fn get_transform_feedback_object(&mut self, tfb_object_addr: u64) -> u32 {
        self.runtime.get_transform_feedback_object(tfb_object_addr)
    }

    pub fn index_offset(&self) -> usize {
        self.runtime.index_offset()
    }

    /// Set the GPU memory manager for GPU->CPU address translation.
    ///
    /// Upstream: `gpu_memory` is set per-channel via channel setup caches.
    pub fn set_gpu_memory(&mut self, gpu_memory: Box<dyn GpuMemoryAccess>) {
        // The CPU's GetFlushArea reads the adapter under this same mutex.
        // ChannelSetupCaches updates upstream's pointer under the cache lock;
        // our separately installed trait object must follow that contract too.
        let _guard = self.mutex.lock();
        self.gpu_memory = Some(gpu_memory);
    }

    /// Clear the per-channel GPU-memory owner when the bound channel is released.
    pub fn clear_gpu_memory(&mut self) {
        let _guard = self.mutex.lock();
        self.gpu_memory = None;
    }

    /// Set the device memory accessor for reading/writing guest physical memory.
    ///
    /// Upstream: `device_memory` is bound at construction.
    pub fn set_device_memory(&mut self, device_memory: Box<dyn DeviceMemoryAccess>) {
        let _guard = self.mutex.lock();
        self.device_memory = Some(device_memory);
    }

    /// Port of inherited `ChannelSetupCaches::CreateChannel`.
    pub fn create_channel(&mut self, channel: &ChannelState) {
        self.channel_caches.create_channel(channel);
    }

    /// Port of inherited `ChannelSetupCaches::BindToChannel`.
    pub fn bind_to_channel(&mut self, channel_id: i32) {
        self.channel_caches.bind_to_channel(channel_id);
    }

    /// Port of inherited `ChannelSetupCaches::EraseChannel`.
    pub fn erase_channel(&mut self, channel_id: i32) {
        self.channel_caches.erase_channel(channel_id);
    }

    pub fn current_channel_state(&self) -> Option<&BufferCacheChannelInfo> {
        self.channel_caches.current_channel_state()
    }

    pub fn current_channel_state_mut(&mut self) -> Option<&mut BufferCacheChannelInfo> {
        self.channel_caches.current_channel_state_mut()
    }

    fn maxwell3d(&self) -> Option<&Maxwell3D> {
        let address = self.channel_caches.maxwell3d?;
        // ChannelState owns this boxed engine and outlives every registered
        // cache entry. Bind/erase keeps the raw address synchronized.
        (address != 0).then(|| unsafe { &*(address as *const Maxwell3D) })
    }

    fn maxwell3d_mut(&mut self) -> Option<&mut Maxwell3D> {
        let address = self.channel_caches.maxwell3d?;
        // GPU cache operations are serialized by the rasterizer/cache locks;
        // no second cache operation may dereference this engine concurrently.
        (address != 0).then(|| unsafe { &mut *(address as *mut Maxwell3D) })
    }

    fn kepler_compute(&self) -> Option<&KeplerCompute> {
        let address = self.channel_caches.kepler_compute?;
        // ChannelState owns this boxed engine and outlives every registered
        // cache entry. Bind/erase keeps the raw address synchronized.
        (address != 0).then(|| unsafe { &*(address as *const KeplerCompute) })
    }

    fn geometry_dirty_flag(flag: DirtyFlag) -> usize {
        match flag {
            DirtyFlag::IndexBuffer => crate::dirty_flags::flags::INDEX_BUFFER as usize,
            DirtyFlag::VertexBuffers => crate::dirty_flags::flags::VERTEX_BUFFERS as usize,
            DirtyFlag::VertexBuffer(index) => {
                (crate::dirty_flags::flags::VERTEX_BUFFER0 + index as u8) as usize
            }
        }
    }

    fn is_geometry_dirty(&self, flag: DirtyFlag) -> bool {
        self.maxwell3d()
            .is_some_and(|maxwell| maxwell.dirty_flags()[Self::geometry_dirty_flag(flag)])
    }

    fn clear_geometry_dirty(&mut self, flag: DirtyFlag) {
        if let Some(maxwell) = self.maxwell3d_mut() {
            maxwell.dirty_flags_mut()[Self::geometry_dirty_flag(flag)] = false;
        }
    }

    #[cfg(test)]
    fn set_geometry_dirty(&mut self, flag: DirtyFlag) {
        if let Some(maxwell) = self.maxwell3d_mut() {
            maxwell.dirty_flags_mut()[Self::geometry_dirty_flag(flag)] = true;
        }
    }

    /// Set the current draw indirect parameters.
    ///
    /// Upstream: `BufferCache<P>::SetDrawIndirect`
    pub fn set_draw_indirect(&mut self, params: Option<DrawIndirectParams>) {
        self.current_draw_indirect = params;
    }

    // -----------------------------------------------------------------------
    // Public API — frame lifecycle
    // -----------------------------------------------------------------------

    /// Advance one frame: run GC, update cache statistics, tick delayed destruction.
    ///
    /// Upstream: `BufferCache<P>::TickFrame`
    ///
    pub fn tick_frame(&mut self) {
        // Homebrew console apps don't create or bind any channels, so this will be None.
        if !self.channel_caches.has_current_channel_state() {
            return;
        }

        self.runtime.tick_frame(&mut self.slot_buffers);

        // Calculate hits and shots and move hit bits to the right (shift history window).
        // Upstream: std::reduce + std::copy_n to shift history arrays left by one.
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            let hits: u32 = cs.uniform_cache_hits.iter().copied().sum();
            let shots: u32 = cs.uniform_cache_shots.iter().copied().sum();

            // Shift history: copy [0..N-1] into [1..N], then zero slot 0.
            for i in (1..cs.uniform_cache_hits.len()).rev() {
                cs.uniform_cache_hits[i] = cs.uniform_cache_hits[i - 1];
            }
            for i in (1..cs.uniform_cache_shots.len()).rev() {
                cs.uniform_cache_shots[i] = cs.uniform_cache_shots[i - 1];
            }
            cs.uniform_cache_hits[0] = 0;
            cs.uniform_cache_shots[0] = 0;

            // Determine whether to skip the cache for small uniform buffers.
            // Upstream: skip_preferred = hits * 256 < shots * 251
            let skip_preferred = hits.wrapping_mul(256) < shots.wrapping_mul(251);
            cs.uniform_buffer_skip_cache_size = if skip_preferred {
                DEFAULT_SKIP_CACHE_SIZE
            } else {
                0
            };
        }

        if self.runtime.can_report_memory_usage() {
            self.total_used_memory = self.runtime.get_device_memory_usage();
        }

        if self.total_used_memory >= self.minimum_memory {
            self.run_garbage_collector();
        }

        self.frame_tick += 1;

        self.delayed_destruction_ring.tick();

        // Lichii TickFrame (buffer_cache.h:217-226). Pages draws wrote: their
        // early downloads, now that the frame's work is recorded.
        self.record_early_downloads();
        self.early_bytes_this_frame = 0;
        // Read downloads no thread waited for (the other ranges the guest read
        // before, early ones).
        if !P::IS_OPENGL {
            if let Some(front_tick) = self.read_downloads.front().map(|download| download.tick) {
                let _ = self.runtime.is_free_now(front_tick);
            }
        }
        self.write_completed_read_downloads();

        // Free deferred staging buffers from last frame.
        // Upstream: for (auto& buffer : async_buffers_death_ring) {
        //     runtime.FreeDeferredStagingBuffer(buffer);
        // }
        for buffer in self.async_buffers_death_ring.iter_mut() {
            self.runtime.free_deferred_staging_buffer(buffer);
        }
        self.async_buffers_death_ring.clear();
    }

    // -----------------------------------------------------------------------
    // Public API — memory writes
    // -----------------------------------------------------------------------

    /// Upstream `BufferCache<P>::UnmapGPUMemory`: invalidates cached virtual
    /// ranges (only meaningful for runtimes with multi-range storage).
    pub fn unmap_gpu_memory(&self, as_id: usize, gpu_addr: u64, size: usize) {
        if self.runtime.supports_multi_range_storage() {
            self.virtual_ranges.unmap(as_id, gpu_addr, size as u64);
        }
    }

    /// Notify the cache that a CPU write happened at `[device_addr, device_addr+size)`.
    ///
    /// Upstream: `BufferCache<P>::WriteMemory`
    pub fn write_memory(&mut self, device_addr: VAddr, size: u64) {
        // Lichii WriteMemory (commit 8f1435f8db).
        self.nx2_note_list_host_write(device_addr, size);
        if self.is_region_gpu_modified(device_addr, size as usize) {
            // Lichii WriteMemory (buffer_cache.h:279-281): the guest's newer
            // bytes are already in guest memory, so a read download over them
            // is cut, not landed.
            self.clear_replaced_download(device_addr, size);
            self.gpu_modified_ranges
                .subtract(device_addr, size as usize);
        }
        self.memory_tracker
            .mark_region_as_cpu_modified(device_addr, size);
    }

    /// `write_memory` with Lichii's two extra arguments. With
    /// `keep_page_gpu_data`, when the written range's pages hold no
    /// GPU-written data, the range is marked CPU-modified at once; with
    /// `engine_write` too (the GPU's own engine writes: constant buffer data,
    /// inline-to-memory uploads, whose bytes are already in guest memory) the
    /// pages stay tracked (`mark_region_as_written_tracked`): untracking them
    /// and tracking them again at the next upload changed their host
    /// protection twice for writes no guest CPU access saw. Otherwise it is
    /// `write_memory`.
    ///
    /// Lichii `BufferCache::WriteMemory(device_addr, size, keep_page_gpu_data,
    /// engine_write)` (buffer_cache.h:241-270), absent from Eden; Rust has no
    /// default arguments, so `write_memory` keeps Eden's two-argument form.
    /// Not ported: `Nx2NoteListHostWrite`, `NoteUniformWrite`,
    /// `ForgetEarlyLanded` and `MarkVertexBuffersStale` (command list copies,
    /// uniform keeps, EDEN_NX2_READ_CHECK and repacked vertex buffers, absent
    /// from ruzu), and its upload of the CPU's bytes on the scheduler's owner
    /// when the pages do hold GPU-written data (buffer_cache.h:283-330), where
    /// ruzu keeps its `write_memory` behaviour.
    pub fn write_memory_with(
        &mut self,
        device_addr: VAddr,
        size: u64,
        keep_page_gpu_data: bool,
        engine_write: bool,
    ) {
        if keep_page_gpu_data {
            let page_begin = device_addr & !(DEVICE_PAGESIZE - 1);
            let page_end = device_addr
                .wrapping_add(size)
                .wrapping_add(DEVICE_PAGESIZE - 1)
                & !(DEVICE_PAGESIZE - 1);
            if !self.is_region_gpu_modified(page_begin, page_end.wrapping_sub(page_begin) as usize)
            {
                if engine_write {
                    self.memory_tracker
                        .mark_region_as_written_tracked(device_addr, size);
                } else {
                    self.memory_tracker
                        .mark_region_as_cpu_modified(device_addr, size);
                }
                return;
            }
        }
        self.write_memory(device_addr, size);
    }

    /// Takes guest CPU writes out of the GPU-written ranges before they are
    /// applied: a read download over them is cut, not landed.
    ///
    /// Lichii `BufferCache::ClaimCpuWrites` (buffer_cache.h:2165-2173),
    /// absent from Eden.
    pub fn claim_cpu_writes(&mut self, ranges: &[(u64, usize)]) {
        for &(device_addr, size) in ranges {
            if self.is_region_gpu_modified(device_addr, size) {
                self.clear_replaced_download(device_addr, size as u64);
                self.gpu_modified_ranges.subtract(device_addr, size);
            }
        }
    }

    /// Notify the cache about a cached (deferred) CPU write.
    ///
    /// Upstream: `BufferCache<P>::CachedWriteMemory`
    ///
    pub fn cached_write_memory(&mut self, device_addr: VAddr, size: u64) {
        let is_dirty = self.is_region_registered(device_addr, size as usize);
        if !is_dirty {
            return;
        }
        let aligned_start = device_addr & !(DEVICE_PAGESIZE - 1);
        let aligned_end = device_addr
            .wrapping_add(size)
            .wrapping_add(DEVICE_PAGESIZE - 1)
            & !(DEVICE_PAGESIZE - 1);
        if !self.is_region_gpu_modified(
            aligned_start,
            aligned_end.wrapping_sub(aligned_start) as usize,
        ) {
            self.write_memory(device_addr, size);
            return;
        }
        // Upstream: device_memory.ReadBlockUnsafe(device_addr, tmp_buffer.data(), size)
        //           InlineMemoryImplementation(device_addr, size, tmp_buffer)
        //
        // Async read-back (DIFF.md 2026-11-15): this applies a gathered guest
        // CPU write whose bytes are already in guest memory. Lichii applies
        // those through ClaimCpuWrites, which cuts read downloads with
        // ClearReplacedDownload instead of landing them (buffer_cache.h:2164-
        // 2173). Cut them here, so InlineMemoryImplementation's ClearDownload
        // finds none to land (and never waits for the host GPU).
        self.clear_replaced_download(device_addr, size);
        // Lichii CachedWriteMemory (commit 8f1435f8db).
        self.nx2_note_list_host_write(device_addr, size);
        if let Some(ref dm) = self.device_memory {
            let mut tmp_buffer = std::mem::take(&mut self.tmp_buffer);
            tmp_buffer.resize(size as usize, 0);
            dm.read_block_unsafe(device_addr, &mut tmp_buffer);
            self.inline_memory_implementation(device_addr, size as usize, &tmp_buffer);
            self.tmp_buffer = tmp_buffer;
        } else {
            log::warn!(
                "cached_write_memory: GPU-modified region at {:#x}+{} — device_memory \
                 not available; falling back to write_memory",
                device_addr,
                size
            );
            self.write_memory(device_addr, size);
        }
    }

    /// Called when a CPU write is detected. Returns true if the caller must
    /// flush GPU-modified data first.
    ///
    /// Upstream: `BufferCache<P>::OnCPUWrite`
    pub fn on_cpu_write(&mut self, device_addr: VAddr, size: u64) -> bool {
        let is_dirty = self.is_region_registered(device_addr, size as usize);
        if !is_dirty {
            return false;
        }
        if self
            .memory_tracker
            .is_region_gpu_modified(device_addr, size)
        {
            return true;
        }
        self.write_memory(device_addr, size);
        false
    }

    /// Download GPU-modified memory back to the CPU for the given range.
    ///
    /// Upstream: `BufferCache<P>::DownloadMemory`
    ///
    /// Lichii (buffer_cache.h:437-460): after a read added an area to
    /// `cpu_read_ranges`, the download takes the GPU-modified bytes of every
    /// range the guest read too, in one wait (`download_ranges_memory`).
    pub fn download_memory(&mut self, device_addr: VAddr, size: u64) {
        if P::USE_MEMORY_MAPS && self.download_cpu_read_ranges {
            self.download_cpu_read_ranges = false;
            let ranges = self.ranges_with_cpu_read_ranges(device_addr, size);
            self.download_ranges_memory(&ranges);
            return;
        }
        let mut buffer_ids: SmallVec<[BufferId; 4]> = SmallVec::new();
        self.for_each_buffer_in_range(device_addr, size, |buffer_id, _buffer| {
            buffer_ids.push(buffer_id);
        });
        for buffer_id in buffer_ids {
            self.download_buffer_memory_range(buffer_id, device_addr, size);
        }
    }

    /// Get the flush area for a device address range.
    ///
    /// Upstream: `BufferCache<P>::GetFlushArea`
    pub fn get_flush_area(
        &mut self,
        device_addr: VAddr,
        size: u64,
    ) -> Option<RasterizerDownloadArea> {
        let device_addr_start_aligned = device_addr & !(DEVICE_PAGESIZE - 1);
        let device_addr_end_aligned = device_addr
            .wrapping_add(size)
            .wrapping_add(DEVICE_PAGESIZE - 1)
            & !(DEVICE_PAGESIZE - 1);

        if self
            .memory_tracker
            .is_region_preflushable(device_addr, size)
            && !self.has_gpu_writes_not_downloaded_at_fence(
                device_addr_start_aligned, device_addr_end_aligned - device_addr_start_aligned)
        {
            // Lichii GetFlushArea (buffer_cache.h:366-371): fence downloads
            // keep it, once the first read's download is in guest memory.
            let in_flight = self.read_downloads.iter().any(|download| {
                range_set_intersects(
                    &download.write_ranges,
                    device_addr_start_aligned,
                    device_addr_end_aligned - device_addr_start_aligned,
                )
            });
            self.forget_read_traps(device_addr_start_aligned,
                device_addr_end_aligned - device_addr_start_aligned);
            return Some(RasterizerDownloadArea {
                start_address: device_addr_start_aligned,
                end_address: device_addr_end_aligned,
                preemtive: !in_flight,
                in_flight,
            });
        }

        let mut preemtive = !self.is_region_gpu_modified(
            device_addr_start_aligned,
            device_addr_end_aligned.wrapping_sub(device_addr_start_aligned) as usize,
        );
        // Lichii GetFlushArea (buffer_cache.h:379-403; its EDEN_NX2_READ_CHECK
        // part is not ported).
        self.note_read_back(device_addr_start_aligned, device_addr_end_aligned, !preemtive);
        if !preemtive
            && !self.read_downloads.is_empty()
            && self.read_downloads_cover(
                device_addr_start_aligned,
                device_addr_end_aligned - device_addr_start_aligned,
            )
        {
            // All of it on its way for an earlier read: no new copies. The
            // core took the trap, as below.
            self.forget_read_traps(device_addr_start_aligned,
                device_addr_end_aligned - device_addr_start_aligned);
            if !self.write_finished_read_downloads(
                device_addr_start_aligned,
                device_addr_end_aligned - device_addr_start_aligned,
            ) {
                return Some(RasterizerDownloadArea {
                    start_address: device_addr_start_aligned,
                    end_address: device_addr_end_aligned,
                    preemtive,
                    in_flight: true,
                });
            }
            // The host GPU had run them: in guest memory now, nothing is left
            // to wait for.
            preemtive = !self.is_region_gpu_modified(
                device_addr_start_aligned,
                device_addr_end_aligned.wrapping_sub(device_addr_start_aligned) as usize,
            );
            if preemtive {
                return Some(RasterizerDownloadArea {
                    start_address: device_addr_start_aligned,
                    end_address: device_addr_end_aligned,
                    preemtive,
                    in_flight: false,
                });
            }
        }
        if self.async_buffer_downloads() {
            self.memory_tracker.mark_region_as_preflushable(
                device_addr_start_aligned,
                device_addr_end_aligned.wrapping_sub(device_addr_start_aligned),
            );
        } else if !preemtive && P::USE_MEMORY_MAPS {
            // Lichii GetFlushArea (buffer_cache.h:418-422): native titles keep
            // read traps and flush on demand; the guest soon reads this area
            // again, so later downloads take it too.
            self.cpu_read_ranges.add(
                device_addr_start_aligned,
                (device_addr_end_aligned - device_addr_start_aligned) as usize,
            );
            self.download_cpu_read_ranges = true;
        }
        self.forget_read_traps(device_addr_start_aligned,
            device_addr_end_aligned - device_addr_start_aligned);

        Some(RasterizerDownloadArea {
            start_address: device_addr_start_aligned,
            end_address: device_addr_end_aligned,
            preemtive,
            in_flight: false,
        })
    }

    /// Lichii AsyncBufferDownloads. Keep the existing fence policy for memory
    /// adapters without read traps and NCE, whose fault path cannot service them.
    fn async_buffer_downloads(&self) -> bool {
        !self.gpu_memory.as_ref().is_some_and(|memory| memory.uses_native_tiling())
            || !self.device_memory.as_ref().is_some_and(|memory| memory.supports_read_traps())
            || *common::settings::values().cpu_backend.get_value()
                == common::settings_enums::CpuBackend::Nce
    }

    pub fn flushes_on_cpu_read(&self) -> bool { !self.async_buffer_downloads() }

    pub fn forget_read_traps(&mut self, address: u64, size: u64) {
        let begin = address & !(DEVICE_PAGESIZE - 1);
        let end = (address + size).div_ceil(DEVICE_PAGESIZE) * DEVICE_PAGESIZE;
        self.read_trapped_ranges.subtract(begin, end - begin);
    }

    fn arm_read_traps(&mut self, address: u64, size: u64) {
        let begin = address & !(DEVICE_PAGESIZE - 1);
        let end = (address + size).div_ceil(DEVICE_PAGESIZE) * DEVICE_PAGESIZE;
        let memory = self.device_memory.as_ref().expect("read-trap policy needs memory owner");
        self.read_trapped_ranges.arm_with(begin, end - begin, |part, length| {
            memory.arm_read_traps(part, length as usize);
        });
    }

    fn has_gpu_writes_not_downloaded_at_fence(&mut self, address: u64, size: u64) -> bool {
        if self.async_buffer_downloads() { return false; }
        let mut downloads = Vec::new();
        self.memory_tracker.for_each_download_range(address, size, false,
            &mut |start, length| downloads.push((start, length)));
        for (start, length) in downloads {
            let mut covered = 0;
            self.memory_tracker.for_each_preflushable_range(start, length, &mut |lower, size| {
                covered += (lower + size).min(start + length).saturating_sub(lower.max(start));
            });
            if covered < length { return true; }
        }
        false
    }

    fn queue_fence_download(&mut self, address: u64, size: u64) {
        if self.async_buffer_downloads() {
            self.uncommitted_gpu_modified_ranges.add(address, size as usize);
            return;
        }
        let end = address + size;
        let mut queued = 0;
        self.memory_tracker.for_each_preflushable_range(address, size, &mut |begin, length| {
            let lower = begin.max(address);
            let upper = (begin + length).min(end);
            if lower < upper {
                self.uncommitted_gpu_modified_ranges.add(lower, (upper - lower) as usize);
                queued += upper - lower;
            }
        });
        if queued < size { self.arm_read_traps(address, size); }
    }

    /// Inline a small memory write directly into the buffer.
    ///
    /// Upstream: `BufferCache<P>::InlineMemory`
    pub fn inline_memory(
        &mut self,
        dest_address: VAddr,
        copy_size: usize,
        inlined_buffer: &[u8],
    ) -> bool {
        let is_dirty = self.is_region_registered(dest_address, copy_size);
        if !is_dirty {
            return false;
        }
        let aligned_start = dest_address & !(DEVICE_PAGESIZE - 1);
        let aligned_end = dest_address
            .wrapping_add(copy_size as u64)
            .wrapping_add(DEVICE_PAGESIZE - 1)
            & !(DEVICE_PAGESIZE - 1);
        if !self.is_region_gpu_modified(
            aligned_start,
            aligned_end.wrapping_sub(aligned_start) as usize,
        ) {
            return false;
        }
        self.inline_memory_implementation(dest_address, copy_size, inlined_buffer);
        true
    }

    // -----------------------------------------------------------------------
    // Public API — buffer binding (graphics)
    // -----------------------------------------------------------------------

    /// Bind a graphics uniform buffer.
    ///
    /// Upstream: `BufferCache<P>::BindGraphicsUniformBuffer`
    pub fn bind_graphics_uniform_buffer(
        &mut self,
        stage: usize,
        index: u32,
        gpu_addr: u64,
        size: u32,
    ) {
        // The guest can explicitly bind address zero (e.g. an unused shader CB).
        // Preserve the existing null-buffer representation and declared size.
        // Upstream dereferences an empty optional here; do not reproduce that UB
        // or silently accept arbitrary nonzero unmapped addresses.
        if gpu_addr == 0 {
            self.bind_graphics_uniform_buffer_with_device_addr(stage, index, 0, size);
            return;
        }
        // Upstream: const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr))
            .unwrap_or_else(|| panic!(
                "uniform-buffer GPU address must map to device memory: stage={stage} index={index} gpu_addr={gpu_addr:#x} size={size:#x}"
            ));
        self.bind_graphics_uniform_buffer_with_device_addr(stage, index, device_addr, size);
    }

    /// Bind a graphics uniform buffer with an already-resolved device address.
    ///
    /// This mirrors `BindGraphicsUniformBuffer` but lets the OpenGL rasterizer
    /// reuse an already-held channel memory-manager guard while it holds the
    /// cache mutexes. Upstream reads `gpu_memory->GpuToCpuAddress` through a
    /// raw Maxwell/GPU pointer, not through an extra Rust mutex.
    pub fn bind_graphics_uniform_buffer_with_device_addr(
        &mut self,
        stage: usize,
        index: u32,
        device_addr: u64,
        size: u32,
    ) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        let binding = Binding {
            device_addr,
            size,
            buffer_id: NULL_BUFFER_ID,
            ..NULL_BINDING
        };
        if stage < NUM_STAGES as usize && (index as usize) < NUM_GRAPHICS_UNIFORM_BUFFERS as usize {
            cs.uniform_buffers[stage][index as usize] = binding;
        }
    }

    /// Disable a graphics uniform buffer.
    ///
    /// Upstream: `BufferCache<P>::DisableGraphicsUniformBuffer`
    pub fn disable_graphics_uniform_buffer(&mut self, stage: usize, index: u32) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if stage < NUM_STAGES as usize && (index as usize) < NUM_GRAPHICS_UNIFORM_BUFFERS as usize {
            cs.uniform_buffers[stage][index as usize] = NULL_BINDING;
        }
    }

    /// Update all graphics buffer bindings.
    ///
    /// Upstream: `BufferCache<P>::UpdateGraphicsBuffers`
    pub fn update_graphics_buffers(&mut self, is_indexed: bool) {
        if !self.channel_caches.has_current_channel_state() {
            return;
        }
        loop {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.has_deleted_buffers = false;
            }
            self.do_update_graphics_buffers(is_indexed);
            if let Some(cs) = self.channel_caches.current_channel_state() {
                if !cs.has_deleted_buffers {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Update graphics buffer bindings using caller-provided GPU address helpers.
    ///
    /// This mirrors `UpdateGraphicsBuffers` but lets the OpenGL rasterizer reuse
    /// an already-held channel memory-manager guard while cache mutexes are held.
    /// Upstream reads these values through `gpu_memory` without an extra Rust
    /// mutex, so this preserves ordering without re-entering the channel lock.
    pub fn update_graphics_buffers_with_gpu_resolver(
        &mut self,
        is_indexed: bool,
        mut gpu_to_cpu_address: impl FnMut(u64) -> Option<u64>,
        mut is_within_gpu_address_range: impl FnMut(u64) -> bool,
        mut max_continuous_range: impl FnMut(u64, u64) -> u64,
    ) {
        if !self.channel_caches.has_current_channel_state() {
            return;
        }
        loop {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.has_deleted_buffers = false;
            }
            self.do_update_graphics_buffers_with_gpu_resolver(
                is_indexed,
                &mut gpu_to_cpu_address,
                &mut is_within_gpu_address_range,
                &mut max_continuous_range,
            );
            if let Some(cs) = self.channel_caches.current_channel_state() {
                if !cs.has_deleted_buffers {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Update all compute buffer bindings.
    ///
    /// Upstream: `BufferCache<P>::UpdateComputeBuffers`
    pub fn update_compute_buffers(&mut self) {
        if !self.channel_caches.has_current_channel_state() {
            return;
        }
        loop {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.has_deleted_buffers = false;
            }
            self.do_update_compute_buffers();
            if let Some(cs) = self.channel_caches.current_channel_state() {
                if !cs.has_deleted_buffers {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Bind host geometry buffers (index + vertex).
    ///
    /// Upstream: `BufferCache<P>::BindHostGeometryBuffers`
    ///
    pub fn bind_host_geometry_buffers(&mut self, is_indexed: bool) {
        if is_indexed {
            self.bind_host_index_buffer();
        } else if !P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT {
            let quad_draw = self.maxwell3d().and_then(|maxwell| {
                let draw_state = maxwell.draw_manager_state();
                matches!(
                    draw_state.topology,
                    crate::engines::maxwell_3d::PrimitiveTopology::Quads
                        | crate::engines::maxwell_3d::PrimitiveTopology::QuadStrip
                )
                .then_some((
                    draw_state.topology,
                    draw_state.vertex_buffer.first,
                    draw_state.vertex_buffer.count,
                ))
            });
            if let Some((topology, first, count)) = quad_draw {
                self.runtime.bind_quad_index_buffer(topology, first, count);
            }
        }
        self.bind_host_vertex_buffers();
        self.bind_host_transform_feedback_buffers();
        // Upstream: if (current_draw_indirect) { BindHostDrawIndirectBuffers(); }
        if self.current_draw_indirect.is_some() {
            self.bind_host_draw_indirect_buffers();
        }
    }

    /// Bind host stage buffers.
    ///
    /// Upstream: `BufferCache<P>::BindHostStageBuffers`
    pub fn bind_host_stage_buffers(&mut self, stage: usize) {
        {
            let _scope = crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BindUniform);
            self.bind_host_graphics_uniform_buffers(stage);
        }
        {
            let _scope = crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BindStorage);
            self.bind_host_graphics_storage_buffers(stage);
        }
        self.bind_host_graphics_texture_buffers(stage);
    }

    /// Bind host compute buffers.
    ///
    /// Upstream: `BufferCache<P>::BindHostComputeBuffers`
    pub fn bind_host_compute_buffers(&mut self) {
        self.bind_host_compute_uniform_buffers();
        self.bind_host_compute_storage_buffers();
        self.bind_host_compute_texture_buffers();
        if self.any_buffer_uploaded {
            self.runtime.post_copy_barrier();
            self.any_buffer_uploaded = false;
        }
    }

    /// Set the uniform buffer state for graphics stages.
    ///
    /// Upstream: `BufferCache<P>::SetUniformBuffersState`
    /// # Safety
    ///
    /// `sizes` must remain at a stable address until another graphics
    /// pipeline replaces it or the channel is destroyed. Upstream stores the
    /// same non-owning pointer in `BufferCacheChannelInfo`.
    pub unsafe fn set_uniform_buffers_state(
        &mut self,
        mask: &[u32; NUM_STAGES as usize],
        sizes: &UniformBufferSizes,
    ) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if cs.enabled_uniform_buffer_masks != *mask {
            cs.fast_bound_uniform_buffers.fill(0);
            if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
                cs.dirty_uniform_buffers.fill(!0u32);
                cs.uniform_buffer_binding_sizes =
                    [[0u32; NUM_GRAPHICS_UNIFORM_BUFFERS as usize]; NUM_STAGES as usize];
            }
        }
        cs.enabled_uniform_buffer_masks = *mask;
        cs.uniform_buffer_sizes = Some(NonNull::from(sizes));
    }

    /// Set the uniform buffer state for compute.
    ///
    /// Upstream: `BufferCache<P>::SetComputeUniformBufferState`
    /// # Safety
    ///
    /// `sizes` must remain at a stable address until another compute pipeline
    /// replaces it or the channel is destroyed. Upstream stores the same
    /// non-owning pointer in `BufferCacheChannelInfo`.
    pub unsafe fn set_compute_uniform_buffer_state(
        &mut self,
        mask: u32,
        sizes: &ComputeUniformBufferSizes,
    ) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        cs.enabled_compute_uniform_buffer_mask = mask;
        cs.compute_uniform_buffer_sizes = Some(NonNull::from(sizes));
    }

    // -----------------------------------------------------------------------
    // Public API — storage buffers
    // -----------------------------------------------------------------------

    /// Unbind all graphics storage buffers for a stage.
    ///
    /// Upstream: `BufferCache<P>::UnbindGraphicsStorageBuffers`
    pub fn unbind_graphics_storage_buffers(&mut self, stage: usize) {
        let limit_dynamic_storage_buffers = self.runtime.should_limit_dynamic_storage_buffers();
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if stage < NUM_STAGES as usize {
            if limit_dynamic_storage_buffers {
                cs.total_graphics_storage_buffers = cs
                    .total_graphics_storage_buffers
                    .wrapping_sub(cs.enabled_storage_buffers[stage].count_ones());
            }
            cs.enabled_storage_buffers[stage] = 0;
            cs.written_storage_buffers[stage] = 0;
        }
    }

    /// Bind a graphics storage buffer.
    ///
    /// Upstream: `BufferCache<P>::BindGraphicsStorageBuffer`
    ///
    pub fn bind_graphics_storage_buffer(
        &mut self,
        stage: usize,
        ssbo_index: usize,
        cbuf_index: u32,
        cbuf_offset: u32,
        is_written: bool,
        indirect_offset: u32,
    ) -> bool {
        if stage >= NUM_STAGES as usize || ssbo_index >= NUM_STORAGE_BUFFERS as usize {
            return false;
        }
        let limit_dynamic_storage_buffers = self.runtime.should_limit_dynamic_storage_buffers();
        let max_dynamic_storage_buffers = self.runtime.max_dynamic_storage_buffers();
        {
            let Some(cs) = self.channel_caches.current_channel_state_mut() else {
                return false;
            };
            let already_enabled = ((cs.enabled_storage_buffers[stage] >> ssbo_index) & 1) != 0;
            if limit_dynamic_storage_buffers && !already_enabled {
                if cs.total_graphics_storage_buffers >= max_dynamic_storage_buffers {
                    log::warn!(
                        "Skipping graphics storage buffer {} due to driver limit {}",
                        ssbo_index,
                        max_dynamic_storage_buffers
                    );
                    return false;
                }
            }
            cs.enabled_storage_buffers[stage] |= 1u64 << ssbo_index;
            cs.written_storage_buffers[stage] |=
                (if is_written { 1u64 } else { 0u64 }) << ssbo_index;
            if limit_dynamic_storage_buffers && !already_enabled {
                cs.total_graphics_storage_buffers =
                    cs.total_graphics_storage_buffers.wrapping_add(1);
            }
        }

        // Upstream: const auto& cbufs = maxwell3d->state.shader_stages[stage];
        //           const GPUVAddr ssbo_addr = cbufs.const_buffers[cbuf_index].address + cbuf_offset;
        //           channel_state->storage_buffers[stage][ssbo_index] =
        //               StorageBufferBinding(ssbo_addr, cbuf_index, is_written);
        let binding = if let Some(maxwell) = self.maxwell3d() {
            let cbuf = maxwell.const_buffer_bindings(stage)[cbuf_index as usize];
            let mut ssbo_addr = cbuf.address.wrapping_add(cbuf_offset as u64);
            if indirect_offset != u32::MAX {
                let holder = self.gpu_memory.as_ref().and_then(|gm| gm.read_u64(ssbo_addr)).unwrap_or(0);
                if holder == 0 {
                    self.channel_caches.current_channel_state_mut().unwrap().storage_buffers[stage][ssbo_index] = NULL_BINDING;
                    return false;
                }
                ssbo_addr = holder.wrapping_add(u64::from(indirect_offset));
            }
            let native = maxwell.native_turing();
            self.storage_buffer_binding(ssbo_addr, cbuf_index, is_written,
                native || indirect_offset != u32::MAX, indirect_offset != u32::MAX, false)
        } else {
            NULL_BINDING
        };
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.storage_buffers[stage][ssbo_index] = binding;
        }
        binding.buffer_id != NULL_BUFFER_ID
    }

    /// Bind a graphics storage buffer using a caller-provided GPU-memory reader.
    ///
    /// This mirrors `BindGraphicsStorageBuffer` but lets the OpenGL rasterizer
    /// reuse an already-held channel memory-manager guard while it holds the
    /// cache mutexes. Upstream reads through `gpu_memory->Read<T>` without an
    /// extra Rust mutex; this path preserves the same behavior without
    /// re-locking the channel memory manager.
    pub fn bind_graphics_storage_buffer_with_gpu_reader(
        &mut self,
        stage: usize,
        ssbo_index: usize,
        cbuf_index: u32,
        cbuf_offset: u32,
        is_written: bool,
        indirect_offset: u32,
        mut gpu_to_cpu_address: impl FnMut(u64) -> Option<u64>,
        mut get_memory_layout_size: impl FnMut(u64) -> u64,
        mut max_continuous_range: impl FnMut(u64, u64) -> u64,
        mut read_block: impl FnMut(u64, &mut [u8]) -> bool,
    ) -> bool {
        if stage >= NUM_STAGES as usize || ssbo_index >= NUM_STORAGE_BUFFERS as usize {
            return false;
        }
        let limit_dynamic_storage_buffers = self.runtime.should_limit_dynamic_storage_buffers();
        let max_dynamic_storage_buffers = self.runtime.max_dynamic_storage_buffers();
        {
            let Some(cs) = self.channel_caches.current_channel_state_mut() else {
                return false;
            };
            let already_enabled = ((cs.enabled_storage_buffers[stage] >> ssbo_index) & 1) != 0;
            if limit_dynamic_storage_buffers && !already_enabled {
                if cs.total_graphics_storage_buffers >= max_dynamic_storage_buffers {
                    log::warn!(
                        "Skipping graphics storage buffer {} due to driver limit {}",
                        ssbo_index,
                        max_dynamic_storage_buffers
                    );
                    return false;
                }
            }
            cs.enabled_storage_buffers[stage] |= 1u64 << ssbo_index;
            cs.written_storage_buffers[stage] |=
                (if is_written { 1u64 } else { 0u64 }) << ssbo_index;
            if limit_dynamic_storage_buffers && !already_enabled {
                cs.total_graphics_storage_buffers =
                    cs.total_graphics_storage_buffers.wrapping_add(1);
            }
        }

        let binding = if let Some(maxwell) = self.maxwell3d() {
            let cbuf = maxwell.const_buffer_bindings(stage)[cbuf_index as usize];
            let mut ssbo_addr = cbuf.address.wrapping_add(cbuf_offset as u64);
            if indirect_offset != u32::MAX {
                let mut bytes = [0; 8];
                let holder = if read_block(ssbo_addr, &mut bytes) { u64::from_le_bytes(bytes) } else { 0 };
                if holder == 0 {
                    self.channel_caches.current_channel_state_mut().unwrap().storage_buffers[stage][ssbo_index] = NULL_BINDING;
                    return false;
                }
                ssbo_addr = holder.wrapping_add(u64::from(indirect_offset));
            }
            self.storage_buffer_binding_with_gpu_reader(
                ssbo_addr,
                cbuf_index,
                is_written,
                maxwell.native_turing() || indirect_offset != u32::MAX,
                indirect_offset != u32::MAX,
                false,
                &mut gpu_to_cpu_address,
                &mut get_memory_layout_size,
                &mut max_continuous_range,
                &mut read_block,
            )
        } else {
            NULL_BINDING
        };
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.storage_buffers[stage][ssbo_index] = binding;
        }
        binding.buffer_id != NULL_BUFFER_ID
    }

    /// Unbind all compute storage buffers.
    ///
    /// Upstream: `BufferCache<P>::UnbindComputeStorageBuffers`
    pub fn unbind_compute_storage_buffers(&mut self) {
        let limit_dynamic_storage_buffers = self.runtime.should_limit_dynamic_storage_buffers();
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if limit_dynamic_storage_buffers {
            cs.total_compute_storage_buffers = cs
                .total_compute_storage_buffers
                .wrapping_sub(cs.enabled_compute_storage_buffers.count_ones());
        }
        cs.enabled_compute_storage_buffers = 0;
        cs.written_compute_storage_buffers = 0;
        cs.image_compute_texture_buffers = 0;
    }

    /// Bind a compute storage buffer.
    ///
    /// Upstream: `BufferCache<P>::BindComputeStorageBuffer`
    pub fn bind_compute_storage_buffer(
        &mut self,
        ssbo_index: usize,
        cbuf_index: u32,
        cbuf_offset: u32,
        is_written: bool,
        indirect_offset: u32,
        write_extent: &shader_recompiler::storage_write_extent::StorageWriteExtent,
    ) {
        let limit_dynamic_storage_buffers = self.runtime.should_limit_dynamic_storage_buffers();
        let max_dynamic_storage_buffers = self.runtime.max_dynamic_storage_buffers();
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if ssbo_index >= cs.compute_storage_buffers.len() {
            log::error!(
                "bind_compute_storage_buffer: index {} exceeds maximum storage buffer count",
                ssbo_index
            );
            return;
        }
        let already_enabled = ((cs.enabled_compute_storage_buffers >> ssbo_index) & 1) != 0;
        if limit_dynamic_storage_buffers && !already_enabled {
            if cs.total_compute_storage_buffers >= max_dynamic_storage_buffers {
                log::warn!(
                    "Skipping compute storage buffer {} due to driver limit {}",
                    ssbo_index,
                    max_dynamic_storage_buffers
                );
                return;
            }
        }
        cs.enabled_compute_storage_buffers |= 1u64 << ssbo_index;
        cs.written_compute_storage_buffers |= (if is_written { 1u64 } else { 0u64 }) << ssbo_index;
        if limit_dynamic_storage_buffers && !already_enabled {
            cs.total_compute_storage_buffers = cs.total_compute_storage_buffers.wrapping_add(1);
        }

        let ssbo_addr = {
            let launch_desc = self
                .kepler_compute()
                .expect("bound BufferCache channel must own KeplerCompute")
                .launch_description();
            if ((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) == 0 {
                log::warn!("Skipped binding SSBO: cbuf index {cbuf_index} is not enabled");
                return;
            }
            assert_ne!((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1, 0);
            launch_desc.const_buffers[cbuf_index as usize]
                .address
                .wrapping_add(cbuf_offset as u64)
        };
        let engine = self.kepler_compute().expect("bound compute owner");
        let native = engine.is_native_mode();
        let qmd = engine.launch_description();
        let block = [qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z];
        let grid = engine.get_indirect_compute_address().is_none()
            .then_some([qmd.grid_dim_x, qmd.grid_dim_y, qmd.grid_dim_z]);
        let table = indirect_offset != u32::MAX;
        let holder = if table { self.gpu_memory.as_ref().and_then(|gm| gm.read_u64(ssbo_addr)).unwrap_or(0) } else { 0 };
        let ssbo_addr = if table { holder.wrapping_add(u64::from(indirect_offset)) } else { ssbo_addr };
        let binding = if table && holder == 0 { NULL_BINDING } else {
            self.storage_buffer_binding(ssbo_addr, cbuf_index, is_written, native, table, true)
        };
        let mut mark = binding.size;
        if native && is_written && binding.size != 0 {
            if let Some(extent) = shader_recompiler::storage_write_extent::resolve_storage_write_extent(write_extent, block, grid) {
                let pointer = self.gpu_memory.as_ref().and_then(|gm| gm.read_u64(ssbo_addr)).unwrap_or(0);
                let pad = pointer.saturating_sub(binding.gpu_addr);
                mark = u64::from(binding.size).min(pad + extent) as u32;
            }
        }
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.compute_storage_buffers[ssbo_index] = binding;
            cs.compute_storage_write_marks[ssbo_index] = mark;
            cs.native_compute_storage_buffers = (cs.native_compute_storage_buffers & !(1u64 << ssbo_index))
                | (u64::from(native) << ssbo_index);
        }
    }

    // -----------------------------------------------------------------------
    // Public API — texture buffers
    // -----------------------------------------------------------------------

    /// Unbind all graphics texture buffers for a stage.
    ///
    /// Upstream: `BufferCache<P>::UnbindGraphicsTextureBuffers`
    pub fn unbind_graphics_texture_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        if stage < NUM_STAGES as usize {
            cs.enabled_texture_buffers[stage] = 0;
            cs.written_texture_buffers[stage] = 0;
            cs.image_texture_buffers[stage] = 0;
        }
    }

    /// Bind a graphics texture buffer.
    ///
    /// Upstream: `BufferCache<P>::BindGraphicsTextureBuffer`
    pub fn bind_graphics_texture_buffer(
        &mut self,
        stage: usize,
        tbo_index: usize,
        gpu_addr: u64,
        size: u32,
        format: PixelFormat,
        is_written: bool,
        is_image: bool,
    ) {
        {
            let Some(cs) = self.channel_caches.current_channel_state_mut() else {
                return;
            };
            cs.enabled_texture_buffers[stage] |= 1u32 << tbo_index;
            cs.written_texture_buffers[stage] |=
                (if is_written { 1u32 } else { 0u32 }) << tbo_index;
            if P::SEPARATE_IMAGE_BUFFER_BINDINGS {
                cs.image_texture_buffers[stage] |=
                    (if is_image { 1u32 } else { 0u32 }) << tbo_index;
            }
        }
        let binding = self.get_texture_buffer_binding(gpu_addr, size, format);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.texture_buffers[stage][tbo_index] = binding;
        }
    }

    /// Unbind all compute texture buffers.
    ///
    /// Upstream: `BufferCache<P>::UnbindComputeTextureBuffers`
    pub fn unbind_compute_texture_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        cs.enabled_compute_texture_buffers = 0;
        cs.written_compute_texture_buffers = 0;
        cs.image_compute_texture_buffers = 0;
    }

    /// Bind a compute texture buffer.
    ///
    /// Upstream: `BufferCache<P>::BindComputeTextureBuffer`
    pub fn bind_compute_texture_buffer(
        &mut self,
        tbo_index: usize,
        gpu_addr: u64,
        size: u32,
        format: PixelFormat,
        is_written: bool,
        is_image: bool,
    ) {
        if tbo_index >= NUM_TEXTURE_BUFFERS as usize {
            log::error!(
                "bind_compute_texture_buffer: index {} exceeds maximum texture buffer count",
                tbo_index
            );
            return;
        }
        {
            let Some(cs) = self.channel_caches.current_channel_state_mut() else {
                return;
            };
            cs.enabled_compute_texture_buffers |= 1u32 << tbo_index;
            cs.written_compute_texture_buffers |=
                (if is_written { 1u32 } else { 0u32 }) << tbo_index;
            if P::SEPARATE_IMAGE_BUFFER_BINDINGS {
                cs.image_compute_texture_buffers |=
                    (if is_image { 1u32 } else { 0u32 }) << tbo_index;
            }
        }
        let binding = self.get_texture_buffer_binding(gpu_addr, size, format);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.compute_texture_buffers[tbo_index] = binding;
        }
    }

    // -----------------------------------------------------------------------
    // Public API — obtain buffers
    // -----------------------------------------------------------------------

    /// Obtain a buffer by GPU virtual address.
    ///
    /// Returns `(buffer_id, offset)` within the buffer.
    ///
    /// Upstream: `BufferCache<P>::ObtainBuffer`
    pub fn obtain_buffer(
        &mut self,
        gpu_addr: u64,
        size: u32,
        sync_info: ObtainBufferSynchronize,
        post_op: ObtainBufferOperation,
    ) -> (BufferId, u32) {
        // Upstream: const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr));
        match device_addr {
            Some(addr) => self.obtain_cpu_buffer(addr, size, sync_info, post_op),
            None => (NULL_BUFFER_ID, 0),
        }
    }

    /// Obtain a buffer by CPU/device address.
    ///
    /// Upstream: `BufferCache<P>::ObtainCPUBuffer`
    pub fn obtain_cpu_buffer(
        &mut self,
        device_addr: VAddr,
        size: u32,
        sync_info: ObtainBufferSynchronize,
        post_op: ObtainBufferOperation,
    ) -> (BufferId, u32) {
        let buffer_id = self.find_buffer(device_addr, size, false);

        match sync_info {
            ObtainBufferSynchronize::FullSynchronize => {
                self.synchronize_buffer(buffer_id, device_addr, size);
            }
            _ => {}
        }

        match post_op {
            ObtainBufferOperation::MarkAsWritten => {
                self.mark_written_buffer(buffer_id, device_addr, size, false);
            }
            ObtainBufferOperation::DiscardWrite => {
                self.clear_download(device_addr, size as u64);
                self.gpu_modified_ranges
                    .subtract(device_addr, size as usize);
            }
            _ => {}
        }

        let offset = self.slot_buffers[buffer_id].offset(device_addr);
        (buffer_id, offset)
    }

    // -----------------------------------------------------------------------
    // Public API — flush / commit
    // -----------------------------------------------------------------------

    /// Flush all cached CPU writes.
    ///
    /// Upstream: `BufferCache<P>::FlushCachedWrites`
    pub fn flush_cached_writes(&mut self) {
        self.memory_tracker.flush_cached_writes();
    }

    /// Return true when there are uncommitted buffers to be downloaded.
    pub fn has_uncommitted_flushes(&self) -> bool {
        !self.uncommitted_gpu_modified_ranges.empty()
            || !self.committed_gpu_modified_ranges.is_empty()
    }

    /// Accumulate current uncommitted ranges into committed.
    ///
    /// Upstream: `BufferCache<P>::AccumulateFlushes`
    pub fn accumulate_flushes(&mut self) {
        if self.uncommitted_gpu_modified_ranges.empty() {
            return;
        }
        // Move uncommitted ranges into a new committed slot.
        let ranges = std::mem::replace(&mut self.uncommitted_gpu_modified_ranges, RangeSet::new());
        self.committed_gpu_modified_ranges.push_back(ranges);
    }

    /// Return true when the caller should wait for async flushes.
    pub fn should_wait_async_flushes(&self) -> bool {
        self.async_buffers
            .front()
            .is_some_and(|buffer| buffer.is_some())
    }

    /// Commit asynchronous downloads.
    ///
    /// Upstream: `BufferCache<P>::CommitAsyncFlushes` delegates to CommitAsyncFlushesHigh.
    pub fn commit_async_flushes(&mut self) {
        self.commit_async_flushes_high();
    }

    /// Commit asynchronous downloads (high priority).
    ///
    /// Upstream: `BufferCache<P>::CommitAsyncFlushesHigh`
    ///
    pub fn commit_async_flushes_high(&mut self) {
        self.accumulate_flushes();

        if self.committed_gpu_modified_ranges.is_empty() {
            self.async_buffers.push_back(None);
            return;
        }

        // Upstream: subtract later committed ranges from earlier ones to avoid double-downloads.
        let committed_ranges = self.committed_gpu_modified_ranges.make_contiguous();
        for index in 0..committed_ranges.len() {
            let (current_and_previous, later_ranges) = committed_ranges.split_at_mut(index + 1);
            let current_intervals = &mut current_and_previous[index];
            for later in later_ranges {
                later.for_each(|start, end| {
                    current_intervals.subtract(start, (end - start) as usize);
                });
            }
        }

        let mut downloads: SmallVec<[(BufferCopy, BufferId); 16]> = SmallVec::new();
        let mut total_size_bytes = 0u64;
        let mut largest_copy = 0u64;
        {
            let committed_ranges = &self.committed_gpu_modified_ranges;
            let page_table = &self.page_table[..];
            let slot_buffers = &mut self.slot_buffers;
            let memory_tracker = &mut self.memory_tracker;
            let gpu_modified_ranges = &self.gpu_modified_ranges;

            for range_set in committed_ranges {
                range_set.for_each(|interval_lower, interval_upper| {
                    let size = interval_upper - interval_lower;
                    let device_addr = interval_lower;
                    Self::for_each_buffer_in_range_impl(
                        page_table,
                        slot_buffers,
                        device_addr,
                        size,
                        |buffer_id, buffer| {
                            let buffer_start = buffer.cpu_addr();
                            let buffer_end = buffer_start.wrapping_add(buffer.size_bytes() as u64);
                            let new_start = buffer_start.max(device_addr);
                            let new_end = buffer_end.min(device_addr.wrapping_add(size));
                            memory_tracker.for_each_download_range(
                                new_start,
                                new_end.wrapping_sub(new_start),
                                false,
                                &mut |device_addr_out, range_size| {
                                    let buffer_addr = buffer.cpu_addr();
                                    gpu_modified_ranges.for_each_in_range(
                                        device_addr_out,
                                        range_size as usize,
                                        |start, end| {
                                            let new_offset = start - buffer_addr;
                                            let new_size = end - start;
                                            downloads.push((
                                                BufferCopy {
                                                    src_offset: new_offset,
                                                    dst_offset: total_size_bytes,
                                                    size: new_size,
                                                },
                                                buffer_id,
                                            ));
                                            const ALIGN: u64 = 64;
                                            const MASK: u64 = !(ALIGN - 1);
                                            total_size_bytes += (new_size + ALIGN - 1) & MASK;
                                            largest_copy = largest_copy.max(new_size);
                                        },
                                    );
                                },
                            );
                        },
                    );
                });
            }
        }
        self.committed_gpu_modified_ranges.clear();

        if downloads.is_empty() {
            self.async_buffers.push_back(None);
            return;
        }

        // Opt-in counterpart of upstream's download byte/copy profiling.
        static TRACE_DOWNLOADS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("RUZU_TRACE_BUFFER_DOWNLOADS").is_some()
        });
        if *TRACE_DOWNLOADS {
            log::info!("Buffer download batch: bytes={} copies={} largest={}",
                total_size_bytes, downloads.len(), largest_copy);
        }

        // Upstream: allocate staging, copy GPU→staging, track for async pop.
        let download_staging = self.runtime.download_staging_buffer(total_size_bytes, true);
        let mut normalized_copies: SmallVec<[BufferCopy; 4]> = SmallVec::new();
        self.runtime.pre_copy_barrier();
        for (copy, buffer_id) in &mut downloads {
            copy.dst_offset += download_staging.offset();
            let copies = [*copy];
            let mut normalized_copy = *copy;
            normalized_copy.src_offset = self.slot_buffers[*buffer_id].cpu_addr() + copy.src_offset;
            let orig_device_addr = normalized_copy.src_offset;
            self.async_downloads
                .add(orig_device_addr, copy.size as usize);
            self.slot_buffers[*buffer_id].mark_usage(copy.src_offset, copy.size);
            self.runtime.copy_buffer_to_staging(
                &download_staging,
                &self.slot_buffers[*buffer_id],
                &copies,
                false,
            );
            normalized_copies.push(normalized_copy);
        }
        self.runtime.post_copy_barrier();

        self.pending_downloads.push_back(normalized_copies);
        self.async_buffers.push_back(Some(download_staging));
    }

    /// Pop completed asynchronous downloads.
    ///
    /// Upstream: `BufferCache<P>::PopAsyncFlushes` delegates to PopAsyncBuffers.
    pub fn pop_async_flushes(&mut self) {
        self.pop_async_buffers();
    }

    #[cfg(test)]
    pub fn test_add_uncommitted_gpu_modified_range(&mut self, addr: u64, size: usize) {
        self.uncommitted_gpu_modified_ranges.add(addr, size);
    }

    #[cfg(test)]
    pub fn test_uncommitted_gpu_modified_ranges_empty(&self) -> bool {
        self.uncommitted_gpu_modified_ranges.empty()
    }

    #[cfg(test)]
    pub fn test_committed_gpu_modified_range_count(&self) -> usize {
        self.committed_gpu_modified_ranges.len()
    }

    #[cfg(test)]
    pub fn test_push_async_flush_buffer(&mut self) {
        self.async_buffers
            .push_back(Some(P::AsyncBuffer::empty_for_test()));
        self.pending_downloads.push_back(SmallVec::new());
    }

    /// Pop completed asynchronous buffers.
    ///
    /// Upstream: `BufferCache<P>::PopAsyncBuffers`
    ///
    pub fn pop_async_buffers(&mut self) {
        // Lichii PopAsyncBuffers (buffer_cache.h:2208-2210): the host GPU is
        // past this fence: the read downloads taken before its copies are
        // complete, and go to guest memory first. Those taken after took their
        // bytes out of its copies (clear_fence_downloads).
        self.write_completed_read_downloads();
        let Some(async_buffer) = self.async_buffers.pop_front() else {
            return;
        };
        let Some(async_buffer) = async_buffer else {
            return;
        };
        let downloads = self
            .pending_downloads
            .pop_front()
            .expect("async buffer and download queues must remain synchronized");
        let base_offset = async_buffer.offset();
        let mapped_memory = async_buffer.mapped_span();
        if let Some(ref dm) = self.device_memory {
            for copy in &downloads {
                let device_addr = copy.src_offset;
                let dst_offset = copy.dst_offset.wrapping_sub(base_offset) as usize;
                let copy_size = copy.size as usize;
                let read_mapped_memory = &mapped_memory[dst_offset..dst_offset + copy_size];
                let mut write_ranges: SmallVec<[(VAddr, VAddr); 4]> = SmallVec::new();
                self.async_downloads.for_each_in_range(
                    device_addr,
                    copy_size,
                    |start, end, _count| {
                        write_ranges.push((start, end));
                    },
                );
                for (start, end) in &write_ranges {
                    let src_start = (*start - device_addr) as usize;
                    let src_end = (*end - device_addr) as usize;
                    dm.write_block_unsafe(*start, &read_mapped_memory[src_start..src_end]);
                }
                self.async_downloads.subtract_with_on_delete(
                    device_addr,
                    copy_size,
                    |start, end| {
                        self.gpu_modified_ranges
                            .subtract(start, (end - start) as usize);
                    },
                );
            }
        }
        self.async_buffers_death_ring.push_back(async_buffer);
    }

    // -----------------------------------------------------------------------
    // Public API — DMA
    // -----------------------------------------------------------------------

    /// Perform a DMA copy between two GPU virtual addresses.
    ///
    /// Upstream: `BufferCache<P>::DMACopy`
    pub fn dma_copy(&mut self, src_address: u64, dest_address: u64, amount: u64) -> bool {
        let cpu_src_address = match self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(src_address))
        {
            Some(a) => a,
            None => return false,
        };
        let cpu_dest_address = match self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(dest_address))
        {
            Some(a) => a,
            None => return false,
        };

        let source_dirty = self.is_region_registered(cpu_src_address, amount as usize);
        let dest_dirty = self.is_region_registered(cpu_dest_address, amount as usize);
        if !source_dirty && !dest_dirty {
            return false;
        }

        self.clear_download(cpu_dest_address, amount);

        // Find (or create) buffers covering source and destination.
        let (buffer_a, buffer_b) = loop {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.has_deleted_buffers = false;
            }
            let buffer_a = self.find_buffer(cpu_src_address, amount as u32, false);
            let buffer_b = self.find_buffer(cpu_dest_address, amount as u32, false);
            if let Some(cs) = self.channel_caches.current_channel_state() {
                if !cs.has_deleted_buffers {
                    break (buffer_a, buffer_b);
                }
            } else {
                break (buffer_a, buffer_b);
            }
        };

        self.synchronize_buffer(buffer_a, cpu_src_address, amount as u32);
        self.synchronize_buffer(buffer_b, cpu_dest_address, amount as u32);

        let src_offset = self.slot_buffers[buffer_a].offset(cpu_src_address);
        let dst_offset = self.slot_buffers[buffer_b].offset(cpu_dest_address);
        let copies = [BufferCopy {
            src_offset: src_offset as u64,
            dst_offset: dst_offset as u64,
            size: amount,
        }];

        // Mirror GPU-modified ranges from source to destination.
        let mut tmp_intervals: SmallVec<[(VAddr, u64); 4]> = SmallVec::new();
        self.gpu_modified_ranges.for_each_in_range(
            cpu_src_address,
            amount as usize,
            |base_start, base_end| {
                let range_size = base_end - base_start;
                let diff = base_start - cpu_src_address;
                let new_base_address = cpu_dest_address + diff;
                tmp_intervals.push((new_base_address, range_size));
                // Also add to uncommitted.
            },
        );
        for &(addr, sz) in &tmp_intervals {
            self.queue_fence_download(addr, sz);
        }
        // Subtraction in this order is important for overlapping copies.
        self.gpu_modified_ranges
            .subtract(cpu_dest_address, amount as usize);
        let has_new_downloads = !tmp_intervals.is_empty();
        for &(addr, sz) in &tmp_intervals {
            // Lichii DMACopy (buffer_cache.h:1485).
            crate::nx2::nx2_mark_gpu_written(addr, sz);
            // Lichii DMACopy (commit 8f1435f8db).
            self.nx2_note_list_write(buffer_b, addr, sz);
            self.gpu_modified_ranges.add(addr, sz as usize);
            // Lichii DMACopy (buffer_cache.h:1495).
            self.note_read_back_write(addr, sz);
        }

        self.slot_buffers[buffer_a].mark_usage(src_offset as u64, amount);
        self.slot_buffers[buffer_b].mark_usage(dst_offset as u64, amount);

        self.runtime.copy_buffer(
            &self.slot_buffers[buffer_b],
            &self.slot_buffers[buffer_a],
            &copies,
            true,
            false,
        );

        if has_new_downloads {
            self.memory_tracker
                .mark_region_as_gpu_modified(cpu_dest_address, amount);
            let should_sync = common::settings::is_gpu_fence_behavior_balanced_published()
                || common::settings::is_gpu_fence_behavior_accurate_published();
            if should_sync {
                self.runtime.finish();
            }
        }

        // Match DeviceGuestMemoryScoped<UnsafeReadWrite>: the host buffer copy
        // must also be reflected in device memory before returning.
        if let Some(ref device_memory) = self.device_memory {
            self.tmp_buffer.resize(amount as usize, 0);
            device_memory.read_block_unsafe(cpu_src_address, &mut self.tmp_buffer);
            device_memory.write_block_unsafe(cpu_dest_address, &self.tmp_buffer);
        }

        true
    }

    /// Perform a DMA clear.
    ///
    /// Upstream: `BufferCache<P>::DMAClear`
    pub fn dma_clear(&mut self, dst_address: u64, amount: u64, value: u32) -> bool {
        let cpu_dst_address = match self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(dst_address))
        {
            Some(a) => a,
            None => return false,
        };
        let dest_dirty = self.is_region_registered(cpu_dst_address, amount as usize);
        if !dest_dirty {
            return false;
        }

        // Upstream: const size_t size = amount * sizeof(u32);
        let size = amount * 4;
        self.clear_download(cpu_dst_address, size);
        self.gpu_modified_ranges
            .subtract(cpu_dst_address, size as usize);

        let buffer_id = self.find_buffer(cpu_dst_address, size as u32, false);
        let offset = self.slot_buffers[buffer_id].offset(cpu_dst_address);
        self.runtime
            .clear_buffer(&self.slot_buffers[buffer_id], offset, size, value);
        self.slot_buffers[buffer_id].mark_usage(offset as u64, size);
        true
    }

    // -----------------------------------------------------------------------
    // Public API — region queries
    // -----------------------------------------------------------------------

    /// Return true when a device region is GPU-modified.
    ///
    /// Upstream: `BufferCache<P>::IsRegionGpuModified`
    pub fn is_region_gpu_modified(&self, addr: VAddr, size: usize) -> bool {
        // Lichii buffer_cache.h:2255: `gpu_modified_ranges.Intersects(addr, size)`.
        self.gpu_modified_ranges.intersects(addr, size)
    }

    /// Return true when a region is registered in the cache.
    ///
    /// Upstream: `BufferCache<P>::IsRegionRegistered`
    pub fn is_region_registered(&self, addr: VAddr, size: usize) -> bool {
        let end_addr = addr.wrapping_add(size as u64);
        let page_end = div_ceil(end_addr, CACHING_PAGESIZE);
        let mut page = addr >> CACHING_PAGEBITS;
        while page < page_end {
            let buffer_id = self.page_table[page as usize];
            if !buffer_id.is_valid() {
                page += 1;
                continue;
            }
            let buffer = &self.slot_buffers[buffer_id];
            let buf_start = buffer.cpu_addr();
            let buf_end = buf_start.wrapping_add(buffer.size_bytes() as u64);
            if buf_start < end_addr && addr < buf_end {
                return true;
            }
            page = div_ceil(end_addr, CACHING_PAGESIZE);
        }
        false
    }

    /// Return true when a device region is CPU-modified.
    ///
    /// Upstream: `BufferCache<P>::IsRegionCpuModified`
    pub fn is_region_cpu_modified(&mut self, addr: VAddr, size: usize) -> bool {
        self.memory_tracker
            .is_region_cpu_modified(addr, size as u64)
    }

    // -----------------------------------------------------------------------
    // Public API — draw indirect
    // -----------------------------------------------------------------------

    /// Get the draw indirect count buffer.
    ///
    /// Upstream: `BufferCache<P>::GetDrawIndirectCount`
    pub fn get_draw_indirect_count(&mut self) -> (BufferId, u32) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return (NULL_BUFFER_ID, 0);
        };
        let binding = cs.count_buffer_binding;
        let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
        (binding.buffer_id, offset)
    }

    /// Get the draw indirect buffer.
    ///
    /// Upstream: `BufferCache<P>::GetDrawIndirectBuffer`
    pub fn get_draw_indirect_buffer(&mut self) -> (BufferId, u32) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return (NULL_BUFFER_ID, 0);
        };
        let binding = cs.indirect_buffer_binding;
        let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
        (binding.buffer_id, offset)
    }

    /// Return the backend buffer handle for a cached buffer id.
    pub fn get_buffer_gpu_handle(&self, buffer_id: BufferId) -> u32 {
        if !buffer_id.is_valid() {
            return 0;
        }
        self.slot_buffers[buffer_id].raw_handle() as u32
    }

    /// Return the native backend buffer handle for same-backend consumers.
    pub fn resolve_backend_buffer_raw(&self, buffer_id: BufferId) -> u64 {
        if !buffer_id.is_valid() {
            return 0;
        }
        self.slot_buffers[buffer_id].raw_handle()
    }

    /// Borrow the backend-owned buffer selected by a cache id.
    ///
    /// This is the typed counterpart of `resolve_backend_buffer_raw` for
    /// backends such as Metal whose command encoder requires the native object
    /// rather than an integer handle.
    pub fn backend_buffer(&self, buffer_id: BufferId) -> Option<&P::Buffer> {
        self.slot_buffers
            .contains(buffer_id)
            .then(|| &self.slot_buffers[buffer_id])
    }

    // -----------------------------------------------------------------------
    // Public API — buffer operations retry loop
    // -----------------------------------------------------------------------

    /// Execute `func` in a retry loop: if any buffers are deleted during the
    /// operation, re-run it.
    pub fn buffer_operations<F>(&mut self, mut func: F)
    where
        F: FnMut(&mut Self),
    {
        loop {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.has_deleted_buffers = false;
            }
            func(self);
            if let Some(cs) = self.channel_caches.current_channel_state() {
                if !cs.has_deleted_buffers {
                    break;
                }
            } else {
                break;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Private helpers — static
    // -----------------------------------------------------------------------

    /// Call `func` for each set bit in `enabled_mask`.
    fn for_each_enabled_bit<F>(enabled_mask: impl Into<u64>, mut func: F)
    where
        F: FnMut(u32),
    {
        let mut enabled_mask: u64 = enabled_mask.into();
        let mut index: u32 = 0;
        while enabled_mask != 0 {
            let disabled_bits = enabled_mask.trailing_zeros();
            index += disabled_bits;
            enabled_mask >>= disabled_bits;
            func(index);
            index += 1;
            enabled_mask >>= 1;
        }
    }

    /// Iterate over all buffers overlapping `[device_addr, device_addr+size)`.
    fn for_each_buffer_in_range<F>(&mut self, device_addr: VAddr, size: u64, mut func: F)
    where
        F: FnMut(BufferId, &mut P::Buffer),
    {
        Self::for_each_buffer_in_range_impl(
            &self.page_table[..],
            &mut self.slot_buffers,
            device_addr,
            size,
            &mut func,
        );
    }

    /// Borrow-split implementation of upstream `ForEachBufferInRange`.
    ///
    /// Passing the page table and slots separately lets callers traverse buffers while mutating
    /// another cache member from the callback, matching the C++ member helper without raw pointers.
    fn for_each_buffer_in_range_impl<F>(
        page_table: &[BufferId],
        slot_buffers: &mut SlotVector<P::Buffer>,
        device_addr: VAddr,
        size: u64,
        mut func: F,
    ) where
        F: FnMut(BufferId, &mut P::Buffer),
    {
        let page_end = div_ceil(device_addr.wrapping_add(size), CACHING_PAGESIZE);
        let mut page = device_addr >> CACHING_PAGEBITS;
        while page < page_end {
            let buffer_id = page_table[page as usize];
            if !buffer_id.is_valid() {
                page += 1;
                continue;
            }
            let buffer = &mut slot_buffers[buffer_id];
            func(buffer_id, buffer);
            let end_addr = buffer.cpu_addr().wrapping_add(buffer.size_bytes() as u64);
            page = div_ceil(end_addr, CACHING_PAGESIZE);
        }
    }

    /// Check if a range fits within a single device page.
    fn is_range_granular(device_addr: VAddr, size: usize) -> bool {
        let device_pagemask = 4096u64 - 1; // Core::DEVICE_PAGEMASK
        (device_addr & !device_pagemask)
            == (device_addr.wrapping_add(size as u64) & !device_pagemask)
    }

    // -----------------------------------------------------------------------
    // Range-set helpers — no longer needed; using common::range_sets::RangeSet directly.
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // Private helpers — operations
    // -----------------------------------------------------------------------

    /// Run the garbage collector: destroy LRU buffers until memory pressure is reduced.
    ///
    /// Upstream: `BufferCache<P>::RunGarbageCollector`
    fn run_garbage_collector(&mut self) {
        let aggressive_gc = self.total_used_memory >= self.critical_memory;
        let ticks_to_destroy: u64 = if aggressive_gc { 60 } else { 120 };
        let num_iterations: usize = if aggressive_gc { 64 } else { 32 };

        // Upstream: lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, clean_up)
        // The callback downloads buffer memory and then deletes the buffer,
        // stopping after num_iterations buffers.
        let tick_threshold = self.frame_tick.wrapping_sub(ticks_to_destroy);
        let mut remaining = num_iterations;
        let mut to_delete: SmallVec<[BufferId; 64]> = SmallVec::new();
        self.lru_cache
            .for_each_item_below(tick_threshold, |buffer_id| {
                if remaining == 0 {
                    return true; // stop
                }
                remaining -= 1;
                to_delete.push(buffer_id);
                false // continue
            });
        for buffer_id in to_delete {
            self.download_buffer_memory(buffer_id);
            self.delete_buffer(buffer_id, false);
        }
    }

    fn bind_host_index_buffer(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let binding = cs.index_buffer;
        let buffer_id = binding.buffer_id;
        let device_addr = binding.device_addr;
        let size = binding.size;

        let inline_indexes = self
            .maxwell3d()
            .map(|maxwell| {
                maxwell
                    .draw_manager_state()
                    .inline_index_draw_indexes
                    .clone()
            })
            .unwrap_or_default();

        self.touch_buffer(buffer_id);
        if inline_indexes.is_empty() {
            self.synchronize_buffer(buffer_id, device_addr, size);
        } else if P::USE_MEMORY_MAPS_FOR_UPLOADS {
            let mut upload_staging = self.runtime.upload_staging_buffer(size as u64);
            upload_staging.mapped_span_mut()[..size as usize]
                .copy_from_slice(&inline_indexes[..size as usize]);
            let copies = [BufferCopy {
                src_offset: upload_staging.offset(),
                dst_offset: 0,
                size: size as u64,
            }];
            self.runtime.copy_buffer_from_staging(
                &self.slot_buffers[buffer_id],
                &upload_staging,
                &copies,
                true,
                false,
            );
        } else {
            self.slot_buffers[buffer_id].immediate_upload(0, &inline_indexes);
        }

        let offset = self.slot_buffers[buffer_id].offset(device_addr);
        let (topology, index_format, first, count, format_size) = self
            .maxwell3d()
            .map(|maxwell| {
                let draw_state = maxwell.draw_manager_state();
                let index = draw_state.index_buffer;
                (
                    draw_state.topology,
                    index.format,
                    index.first,
                    index.count,
                    index.format.size_bytes() as u32,
                )
            })
            .unwrap_or((
                crate::engines::maxwell_3d::PrimitiveTopology::Triangles,
                crate::engines::maxwell_3d::IndexFormat::UnsignedInt,
                0,
                0,
                4,
            ));
        let offset = if P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT {
            offset + first * format_size
        } else {
            offset
        };
        let buffer = &mut self.slot_buffers[buffer_id];
        if !P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT {
            buffer.mark_usage(offset as u64, size as u64);
        }
        self.runtime
            .bind_index_buffer(topology, index_format, first, count, buffer, offset, size);
    }

    /// Bind one host vertex buffer through the backend-specific runtime shape.
    ///
    /// Upstream: `BufferCache<P>::BindHostVertexBuffer`.
    #[allow(dead_code)] // Declared and currently unused by Eden as well.
    fn bind_host_vertex_buffer(
        &mut self,
        index: u32,
        buffer: &mut P::Buffer,
        offset: u32,
        size: u32,
        stride: u32,
    ) {
        self.runtime
            .bind_vertex_buffer(index, buffer, offset, size, stride);
    }

    /// Upstream: `BufferCache<P>::VertexBufferSlot`.
    fn vertex_buffer_slot(&self, index: u32) -> Binding {
        assert!(index < NUM_VERTEX_BUFFERS);
        self.v_buffer[index as usize]
    }

    /// Upstream: `BufferCache<P>::UpdateVertexBufferSlot`.
    fn update_vertex_buffer_slot(&mut self, index: u32, binding: Binding) {
        let slot = &mut self.v_buffer[index as usize];
        if slot.device_addr != binding.device_addr || slot.size != binding.size {
            self.vertex_buffers_serial = self.vertex_buffers_serial.wrapping_add(1);
        }
        *slot = binding;
        if binding.buffer_id != NULL_BUFFER_ID && binding.size != 0 {
            self.enabled_vertex_buffers_mask |= 1u32 << index;
        } else {
            self.enabled_vertex_buffers_mask &= !(1u32 << index);
        }
    }

    fn bind_host_vertex_buffers(&mut self) {
        let mut enabled_mask = self.enabled_vertex_buffers_mask;
        let mut bindings = HostBindings::default();
        let mut last_index = u32::MAX;
        let flush_bindings =
            |cache: &mut Self, bindings: &mut HostBindings, last_index: &mut u32| {
                if bindings.buffer_ids.is_empty() {
                    return;
                }
                bindings.max_index = bindings.min_index + bindings.buffer_ids.len() as u32;
                cache
                    .runtime
                    .bind_vertex_buffers(bindings, &mut cache.slot_buffers);
                *bindings = HostBindings::default();
                *last_index = u32::MAX;
            };

        while enabled_mask != 0 {
            let index = enabled_mask.trailing_zeros();
            enabled_mask &= enabled_mask - 1;
            let binding = self.vertex_buffer_slot(index);
            self.touch_buffer(binding.buffer_id);
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);
            if !self.is_geometry_dirty(DirtyFlag::VertexBuffer(index)) {
                flush_bindings(self, &mut bindings, &mut last_index);
                continue;
            }
            self.clear_geometry_dirty(DirtyFlag::VertexBuffer(index));
            let stride = self
                .maxwell3d()
                .map(|maxwell| maxwell.vertex_stream_info(index).stride as u64)
                .unwrap_or_default();
            let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, binding.size as u64);
            if !bindings.buffer_ids.is_empty() && index != last_index.wrapping_add(1) {
                flush_bindings(self, &mut bindings, &mut last_index);
            }
            if bindings.buffer_ids.is_empty() {
                bindings.min_index = index;
            }
            bindings.buffer_ids.push(binding.buffer_id);
            bindings.offsets.push(offset as u64);
            bindings.sizes.push(binding.size as u64);
            bindings.strides.push(stride);
            last_index = index;
        }
        flush_bindings(self, &mut bindings, &mut last_index);
    }

    fn bind_host_draw_indirect_buffers(&mut self) {
        let include_count = self
            .current_draw_indirect
            .is_some_and(|params| params.include_count);
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let count_binding = cs.count_buffer_binding;
        let indirect_binding = cs.indirect_buffer_binding;

        if include_count {
            self.touch_buffer(count_binding.buffer_id);
            self.synchronize_buffer(
                count_binding.buffer_id,
                count_binding.device_addr,
                count_binding.size,
            );
        }
        self.touch_buffer(indirect_binding.buffer_id);
        self.synchronize_buffer(
            indirect_binding.buffer_id,
            indirect_binding.device_addr,
            indirect_binding.size,
        );
    }

    /// Upstream: `BufferCache<P>::BindHostGraphicsUniformBuffers`
    fn bind_host_graphics_uniform_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let dirty = if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
            cs.dirty_uniform_buffers[stage]
        } else {
            !0u32
        };
        let mask = cs.enabled_uniform_buffer_masks[stage];

        if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.dirty_uniform_buffers[stage] = 0;
            }
        }

        let mut binding_index = 0u32;
        Self::for_each_enabled_bit(mask, |idx| {
            let needs_bind = ((dirty >> idx) & 1) != 0;
            self.bind_host_graphics_uniform_buffer(stage, idx, binding_index, needs_bind);
            if P::NEEDS_BIND_UNIFORM_INDEX {
                binding_index += 1;
            }
        });
    }

    /// Upstream: `BufferCache<P>::BindHostGraphicsUniformBuffer`
    fn bind_host_graphics_uniform_buffer(
        &mut self,
        stage: usize,
        index: u32,
        binding_index: u32,
        needs_bind: bool,
    ) {
        let Some(cs) = self.channel_caches.current_channel_state_mut() else {
            return;
        };
        cs.uniform_cache_shots[0] = cs.uniform_cache_shots[0].wrapping_add(1);
        let binding = cs.uniform_buffers[stage][index as usize];
        let skip_cache_size = cs.uniform_buffer_skip_cache_size;
        let ub_sizes = cs
            .uniform_buffer_sizes
            .expect("graphics pipeline must set uniform-buffer sizes before binding");

        let device_addr = binding.device_addr;
        // SAFETY: SetUniformBuffersState receives the address-stable
        // per-pipeline array. Pipeline caches own every configured pipeline
        // until after the buffer cache is no longer used.
        let used_size = unsafe { ub_sizes.as_ref() }[stage][index as usize];
        // Native bank 24 (root table zero) is lowered to slot 17. An explicit
        // binding takes precedence. Stream the current table for this draw;
        // inline method writes can change it without a constant-buffer rebind.
        if index == 17 && binding.size == 0 && used_size != 0 {
            if let Some(table) = self
                .maxwell3d()
                .filter(|engine| engine.root_tables.loaded)
                .map(|engine| engine.root_tables.tables[0])
            {
                let copied = table.len().min(used_size as usize);
                let bound = if P::IS_OPENGL {
                    self.runtime
                        .bind_fast_uniform_buffer(stage, binding_index, copied as u32);
                    self.runtime
                        .push_fast_uniform_buffer(stage, binding_index, &table[..copied]);
                    true
                } else {
                    self.runtime.with_mapped_uniform_buffer(
                        stage,
                        binding_index,
                        used_size,
                        &mut |span| {
                            span[..copied].copy_from_slice(&table[..copied]);
                            span[copied..].fill(0);
                        },
                    )
                };
                if bound {
                    let cs = self.channel_caches.current_channel_state_mut().unwrap();
                    cs.fast_bound_uniform_buffers[stage] |= 1u32 << binding_index;
                    cs.uniform_buffer_binding_sizes[stage][binding_index as usize] = used_size;
                    return;
                }
            }
        }
        let size = binding.size.min(used_size);
        // Touch the buffer.
        self.touch_buffer(binding.buffer_id);

        let has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
        let offset = if has_host_buffer {
            self.slot_buffers[binding.buffer_id].offset(device_addr)
        } else {
            0
        };
        let needs_alignment_stream = if P::IS_OPENGL || !has_host_buffer {
            false
        } else {
            let alignment = self.runtime.uniform_buffer_alignment();
            alignment > 1 && offset % alignment != 0
        };
        let use_fast_buffer = needs_alignment_stream
            || (has_host_buffer
                && size <= skip_cache_size
                && !self
                    .memory_tracker
                    .is_region_gpu_modified(device_addr, size as u64));

        // Temporary bounded read-only diagnostic; remove before delivery.
        static TRACE: std::sync::LazyLock<Option<(std::path::PathBuf, usize, u32)>> =
            std::sync::LazyLock::new(|| {
                let path = std::env::var_os("RUZU_UNIFORM_TRACE_TRIGGER")?;
                let slot = std::env::var("RUZU_UNIFORM_TRACE_SLOT").ok()?;
                let (stage, index) = slot.split_once(':')?;
                Some((path.into(), stage.parse().ok()?, index.parse().ok()?))
            });
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if let Some((path, trace_stage, trace_index)) = TRACE.as_ref() {
            if stage == *trace_stage && index == *trace_index && path.is_file() {
                let ordinal = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ordinal < 256 {
                    if let Some(dm) = self.device_memory.as_ref() {
                        let mut bytes = vec![0; size as usize];
                        dm.read_block_unsafe(device_addr, &mut bytes);
                        let _ = std::fs::write(path.with_extension(format!("uniform-{ordinal:03}")), bytes);
                        log::info!("Uniform source probe: ordinal={ordinal} stage={stage} index={index} binding={binding_index} address={device_addr:#x} size={size:#x} fast={use_fast_buffer} gpu_modified={} offset={offset:#x}",
                            self.memory_tracker.is_region_gpu_modified(device_addr, size as u64));
                    }
                }
            }
        }

        if use_fast_buffer {
            // Upstream fast path: either BindMappedUniformBuffer or PushFastUniformBuffer.
            let mut fast_buffer_bound = false;
            if P::IS_OPENGL {
                if self.runtime.has_fast_buffer_sub_data() {
                    // Upstream: runtime.PushFastUniformBuffer(stage, binding_index, span)
                    // Read device memory and push it.
                    if let Some(ref dm) = self.device_memory {
                        let should_fast_bind = self
                            .channel_caches
                            .current_channel_state()
                            .is_none_or(|cs| {
                                ((cs.fast_bound_uniform_buffers[stage] >> binding_index) & 1) == 0
                                    || cs.uniform_buffer_binding_sizes[stage]
                                        [binding_index as usize]
                                        != size
                            });
                        if should_fast_bind {
                            self.runtime
                                .bind_fast_uniform_buffer(stage, binding_index, size);
                        }
                        let span = Self::immediate_buffer_with_data(
                            dm.as_ref(),
                            &mut self.immediate_buffer_alloc,
                            device_addr,
                            size as usize,
                        );
                        self.runtime
                            .push_fast_uniform_buffer(stage, binding_index, span);
                        fast_buffer_bound = true;
                    }
                } else {
                    // Upstream: runtime.BindMappedUniformBuffer(stage, binding_index, size)
                    // then copies device memory into the mapped span.
                    if let Some(ref dm) = self.device_memory {
                        let mut write = |span: &mut [u8]| {
                            dm.read_block_unsafe(device_addr, span);
                        };
                        fast_buffer_bound = self.runtime.with_mapped_uniform_buffer(
                            stage,
                            binding_index,
                            size,
                            &mut write,
                        );
                    }
                }
            }
            if fast_buffer_bound {
                if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                    cs.fast_bound_uniform_buffers[stage] |= 1u32 << binding_index;
                    cs.uniform_buffer_binding_sizes[stage][binding_index as usize] = size;
                }
                return;
            }
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.fast_bound_uniform_buffers[stage] |= 1u32 << binding_index;
                cs.uniform_buffer_binding_sizes[stage][binding_index as usize] = size;
            }
            // Upstream stream-buffer path is shared by non-Nvidia OpenGL and Vulkan.
            if let Some(ref dm) = self.device_memory {
                let mut write = |span: &mut [u8]| {
                    dm.read_block_unsafe(device_addr, span);
                };
                if self
                    .runtime
                    .with_mapped_uniform_buffer(stage, binding_index, size, &mut write)
                {
                    return;
                }
            }
        }

        // Classic cached path.
        let sync_cached = self.synchronize_buffer(binding.buffer_id, device_addr, size);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            if sync_cached {
                cs.uniform_cache_hits[0] = cs.uniform_cache_hits[0].wrapping_add(1);
            }
        }

        let has_fast_bound = self.has_fast_uniform_buffer_bound(stage, binding_index);
        let binding_size_differs = if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
            self.channel_caches
                .current_channel_state()
                .map_or(false, |cs| {
                    cs.uniform_buffer_binding_sizes[stage][binding_index as usize] != size
                })
        } else {
            false
        };
        let needs_bind = needs_bind | has_fast_bound | binding_size_differs;
        if !needs_bind {
            return;
        }

        if P::IS_OPENGL {
            let is_copy_bind = if offset != 0 {
                !self.runtime.supports_non_zero_uniform_offset()
            } else {
                false
            };
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                if is_copy_bind {
                    cs.dirty_uniform_buffers[stage] |= 1u32 << index;
                }
            }
        }
        if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.uniform_buffer_binding_sizes[stage][binding_index as usize] = size;
            }
        }
        self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, size as u64);
        self.runtime.bind_uniform_buffer(
            stage,
            binding_index,
            &mut self.slot_buffers[binding.buffer_id],
            offset,
            size,
        );
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.fast_bound_uniform_buffers[stage] &= !(1u32 << binding_index);
        }
    }

    pub fn set_graphics_base_uniform_bindings(
        &mut self,
        bindings: &[u32; super::buffer_cache_base::NUM_STAGES as usize],
    ) {
        self.runtime.set_base_uniform_bindings(bindings);
    }

    pub fn set_graphics_base_storage_bindings(
        &mut self,
        bindings: &[u32; super::buffer_cache_base::NUM_STAGES as usize],
    ) {
        self.runtime.set_base_storage_bindings(bindings);
    }

    pub fn set_enable_storage_buffers(&mut self, enable: bool) {
        self.runtime.set_enable_storage_buffers(enable);
    }

    /// Upstream `BufferCache<P>::ResolveMultiRangeStorage`: records the
    /// host-contiguous segments of `binding` into the graphics or compute
    /// segment pool when the range is split across mappings.
    fn resolve_multi_range_storage(
        &mut self,
        binding: &mut Binding,
        is_written: bool,
        compute: bool,
    ) {
        binding.segment_first = 0;
        binding.segment_count = 0;
        if !self.runtime.supports_multi_range_storage() {
            return;
        }
        if binding.gpu_addr == 0 || binding.size == 0 {
            return;
        }
        if is_written && !self.runtime.prefers_sparse_sources() {
            return;
        }
        let Some(gpu_memory) = self.gpu_memory.as_deref() else {
            return;
        };
        let segments: VirtualSegments = {
            let found = self
                .virtual_ranges
                .query(gpu_memory, binding.gpu_addr, binding.size);
            if found.len() < 2 {
                return;
            }
            found.clone()
        };
        let prefer_sparse = self.runtime.prefers_sparse_sources();
        let mut pool = if compute {
            std::mem::take(&mut self.compute_segments)
        } else {
            std::mem::take(&mut self.graphics_segments)
        };
        let first = pool.len() as u32;
        let mut resolved = true;
        for segment in &segments {
            let buffer_id = self.find_buffer(segment.device_addr, segment.size, prefer_sparse);
            if !buffer_id.is_valid() {
                pool.truncate(first as usize);
                resolved = false;
                break;
            }
            pool.push(MultiRangeSegment {
                buffer_id,
                device_addr: segment.device_addr,
                size: segment.size,
            });
        }
        if resolved {
            binding.segment_first = first;
            binding.segment_count = segments.len() as u32;
        }
        if compute {
            self.compute_segments = pool;
        } else {
            self.graphics_segments = pool;
        }
    }

    /// Upstream `BufferCache<P>::BindMultiRangeStorage`: binds the segments
    /// resolved for `binding` as one runtime buffer. Returns false when the
    /// regular single-buffer path must be used.
    fn bind_multi_range_storage(
        &mut self,
        binding: &Binding,
        is_written: bool,
        compute: bool,
        mut write_mark_limit: u64,
    ) -> bool {
        if !self.runtime.supports_multi_range_storage() {
            return false;
        }
        if binding.segment_count < 2 {
            return false;
        }
        let pool = if compute {
            &self.compute_segments
        } else {
            &self.graphics_segments
        };
        let first = binding.segment_first as usize;
        let count = binding.segment_count as usize;
        if first + count > pool.len() {
            return false;
        }
        let segments: SmallVec<[MultiRangeSegment; 8]> =
            pool[first..first + count].iter().copied().collect();
        if !super::multi_range_refresh::multi_range_segments_live(&segments, |id| {
            self.slot_buffers.contains(id)
        }) {
            return false;
        }
        let as_id = self.gpu_memory.as_deref().map_or(0, GpuMemoryAccess::get_id);
        let key = ((as_id as u64) << 48) ^ binding.gpu_addr;
        self.runtime.reset_multi_range();
        for segment in &segments {
            self.touch_buffer(segment.buffer_id);
            self.synchronize_buffer(segment.buffer_id, segment.device_addr, segment.size);
            let offset = self.slot_buffers[segment.buffer_id].offset(segment.device_addr);
            self.slot_buffers[segment.buffer_id].mark_usage(offset as u64, segment.size as u64);
            if is_written && write_mark_limit != 0 {
                let mark = u64::from(segment.size).min(write_mark_limit) as u32;
                self.mark_written_buffer(segment.buffer_id, segment.device_addr, mark, false);
                if write_mark_limit != u64::MAX { write_mark_limit -= u64::from(mark); }
            }
            self.runtime.push_multi_range_source(
                &self.slot_buffers[segment.buffer_id],
                offset,
                segment.size,
            );
        }
        // Upstream `BindFreshMultiRangeStorage` (multi_range_refresh.h): submission ticks are not
        // content versions (several writes can share a tick, and graphics writes do not update
        // it). Sparse aliases need no copy; gathered fallbacks must be refreshed for every bind.
        self.runtime.invalidate_multi_range(key);
        self.runtime.bind_multi_range_storage_buffer(key, is_written)
    }

    /// Upstream `BufferCache<P>::RefreshMultiRangeSegments`.
    fn refresh_multi_range_segments(&mut self, compute: bool) {
        if !self.runtime.supports_multi_range_storage() {
            return;
        }
        let mut pool = if compute {
            std::mem::take(&mut self.compute_segments)
        } else {
            std::mem::take(&mut self.graphics_segments)
        };
        let prefer_sparse = self.runtime.prefers_sparse_sources();
        // The buffer lookups below may merge buffers: a deleted buffer leaves the pool taken out
        // here, so liveness is checked against the slots again on every pass.
        super::multi_range_refresh::refresh_multi_range_segments(
            &mut pool,
            self,
            |cache, id| cache.slot_buffers.contains(id),
            |cache, address, size| cache.find_buffer(address, size, prefer_sparse),
        );
        if compute {
            self.compute_segments = pool;
        } else {
            self.graphics_segments = pool;
        }
    }

    fn bind_host_graphics_storage_buffers(&mut self, stage: usize) {
        // Upstream: iterates enabled storage buffers, synchronizes, then calls
        // runtime.BindStorageBuffer.
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_storage_buffers[stage];
        let written_mask = cs.written_storage_buffers[stage];
        let bindings = cs.storage_buffers[stage];

        let mut binding_index = 0u32;
        Self::for_each_enabled_bit(mask, |idx| {
            let binding = bindings[idx as usize];
            let is_written = ((written_mask >> idx) & 1) != 0;
            if self.bind_multi_range_storage(&binding, is_written, false, u64::MAX) {
                return;
            }
            self.touch_buffer(binding.buffer_id);
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);

            let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, binding.size as u64);

            if is_written {
                self.mark_written_buffer(binding.buffer_id, binding.device_addr, binding.size, false);
            }

            let buffer = &mut self.slot_buffers[binding.buffer_id];
            self.runtime.bind_storage_buffer(
                stage,
                binding_index,
                buffer,
                offset,
                binding.size,
                is_written,
            );
            if P::NEEDS_BIND_STORAGE_INDEX {
                binding_index += 1;
            }
        });
    }

    fn bind_host_graphics_texture_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_texture_buffers[stage];
        let written_mask = cs.written_texture_buffers[stage];
        let image_mask = cs.image_texture_buffers[stage];
        let bindings = cs.texture_buffers[stage];

        Self::for_each_enabled_bit(mask, |idx| {
            let binding = bindings[idx as usize];
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);

            let is_written = ((written_mask >> idx) & 1) != 0;
            if is_written {
                self.mark_written_buffer(binding.buffer_id, binding.device_addr, binding.size, false);
            }
            let is_image = P::SEPARATE_IMAGE_BUFFER_BINDINGS && ((image_mask >> idx) & 1) != 0;

            let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, binding.size as u64);
            let buffer = &mut self.slot_buffers[binding.buffer_id];
            if is_image {
                self.runtime
                    .bind_image_buffer(buffer, offset, binding.size, binding.format);
            } else {
                self.runtime
                    .bind_texture_buffer(buffer, offset, binding.size, binding.format);
            }
        });
    }

    fn bind_host_transform_feedback_buffers(&mut self) {
        let Some((enabled, layouts)) = self.maxwell3d().map(|maxwell| {
            (
                maxwell.transform_feedback_enabled(),
                maxwell.transform_feedback_state().layouts,
            )
        }) else {
            return;
        };
        if !enabled {
            return;
        }
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let bindings = cs.transform_feedback_buffers;
        let mut host_bindings = HostBindings::default();
        for (index, binding) in bindings.into_iter().enumerate() {
            let layout = layouts[index];
            let has_layout = layout.varying_count != 0 || layout.stride != 0;
            let mut buffer_id = NULL_BUFFER_ID;
            let mut offset = 0;
            let mut size = 0;
            if has_layout
                && binding.buffer_id.is_valid()
                && binding.buffer_id != NULL_BUFFER_ID
                && binding.size != 0
            {
                self.touch_buffer(binding.buffer_id);
                self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);
                self.mark_written_buffer(binding.buffer_id, binding.device_addr, binding.size, false);
                buffer_id = binding.buffer_id;
                offset = self.slot_buffers[buffer_id].offset(binding.device_addr);
                size = binding.size;
                self.slot_buffers[buffer_id].mark_usage(offset as u64, size as u64);
            }
            host_bindings.buffer_ids.push(buffer_id);
            host_bindings.offsets.push(offset as u64);
            host_bindings.sizes.push(size as u64);
            host_bindings.strides.push(0);
        }
        self.runtime
            .bind_transform_feedback_buffers(&host_bindings, &mut self.slot_buffers);
    }

    fn bind_host_compute_uniform_buffers(&mut self) {
        // Upstream: marks all uniform buffers dirty (persistent bindings), then
        // iterates and calls runtime.BindComputeUniformBuffer.
        if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.dirty_uniform_buffers.fill(!0u32);
                cs.fast_bound_uniform_buffers.fill(0);
            }
        }

        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_uniform_buffer_mask;
        let ub_sizes = cs
            .compute_uniform_buffer_sizes
            .expect("compute pipeline must set uniform-buffer sizes before binding");
        let bindings = cs.compute_uniform_buffers;

        let mut binding_index = 0u32;
        Self::for_each_enabled_bit(mask, |idx| {
            let binding = bindings[idx as usize];
            self.touch_buffer(binding.buffer_id);
            // SAFETY: SetComputeUniformBufferState receives the address-stable
            // array owned by the cached compute pipeline.
            let size = binding.size.min(unsafe { ub_sizes.as_ref() }[idx as usize]);
            let has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
            let offset = if has_host_buffer {
                self.slot_buffers[binding.buffer_id].offset(binding.device_addr)
            } else {
                0
            };
            let needs_alignment_stream = if P::IS_OPENGL || !has_host_buffer {
                false
            } else {
                let alignment = self.runtime.uniform_buffer_alignment();
                alignment > 1 && offset % alignment != 0
            };
            if needs_alignment_stream {
                let streamed = if let Some(ref dm) = self.device_memory {
                    let mut write = |span: &mut [u8]| {
                        dm.read_block_unsafe(binding.device_addr, span);
                    };
                    self.runtime
                        .with_mapped_uniform_buffer(0, binding_index, size, &mut write)
                } else {
                    false
                };
                if streamed {
                    return;
                }
            }
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, size);

            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, size as u64);

            let buffer = &mut self.slot_buffers[binding.buffer_id];
            if P::NEEDS_BIND_UNIFORM_INDEX {
                self.runtime
                    .bind_compute_uniform_buffer(binding_index, buffer, offset, size);
            } else {
                self.runtime
                    .bind_uniform_buffer(0, binding_index, buffer, offset, size);
            }
            if P::NEEDS_BIND_UNIFORM_INDEX {
                binding_index += 1;
            }
        });
    }

    fn bind_host_compute_storage_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_storage_buffers;
        let written_mask = cs.written_compute_storage_buffers;
        let bindings = cs.compute_storage_buffers;
        let write_marks = cs.compute_storage_write_marks;
        let native_mask = cs.native_compute_storage_buffers;

        let mut binding_index = 0u32;
        Self::for_each_enabled_bit(mask, |idx| {
            let binding = bindings[idx as usize];
            let is_written = ((written_mask >> idx) & 1) != 0;
            let write_limit = if native_mask & (1u64 << idx) != 0 { u64::from(write_marks[idx as usize]) } else { u64::MAX };
            if self.bind_multi_range_storage(&binding, is_written, true, write_limit) {
                return;
            }
            self.touch_buffer(binding.buffer_id);
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);

            let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, binding.size as u64);

            let mark = if is_written { u64::from(binding.size).min(write_limit) as u32 } else { 0 };
            if mark != 0 {
                self.mark_written_buffer(binding.buffer_id, binding.device_addr, mark, true);
            }

            let buffer = &mut self.slot_buffers[binding.buffer_id];
            // Upstream: NEEDS_BIND_STORAGE_INDEX (OpenGL) uses the indexed
            // compute path; everything else (Vulkan) shares BindStorageBuffer.
            if P::NEEDS_BIND_STORAGE_INDEX {
                self.runtime.bind_compute_storage_buffer(
                    binding_index,
                    buffer,
                    offset,
                    binding.size,
                    is_written,
                );
            } else {
                self.runtime.bind_storage_buffer(
                    0,
                    binding_index,
                    buffer,
                    offset,
                    binding.size,
                    is_written,
                );
            }
            if P::NEEDS_BIND_STORAGE_INDEX {
                binding_index += 1;
            }
        });
    }

    fn bind_host_compute_texture_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_texture_buffers;
        let written_mask = cs.written_compute_texture_buffers;
        let image_mask = cs.image_compute_texture_buffers;
        let bindings = cs.compute_texture_buffers;

        Self::for_each_enabled_bit(mask, |idx| {
            let binding = bindings[idx as usize];
            self.synchronize_buffer(binding.buffer_id, binding.device_addr, binding.size);

            let is_written = ((written_mask >> idx) & 1) != 0;
            if is_written {
                self.mark_written_buffer(binding.buffer_id, binding.device_addr, binding.size, false);
            }
            let is_image = P::SEPARATE_IMAGE_BUFFER_BINDINGS && ((image_mask >> idx) & 1) != 0;

            let offset = self.slot_buffers[binding.buffer_id].offset(binding.device_addr);
            self.slot_buffers[binding.buffer_id].mark_usage(offset as u64, binding.size as u64);
            let buffer = &mut self.slot_buffers[binding.buffer_id];
            if is_image {
                self.runtime
                    .bind_image_buffer(buffer, offset, binding.size, binding.format);
            } else {
                self.runtime
                    .bind_texture_buffer(buffer, offset, binding.size, binding.format);
            }
        });
    }

    /// Upstream: `BufferCache<P>::DoUpdateGraphicsBuffers`
    fn do_update_graphics_buffers(&mut self, is_indexed: bool) {
        self.graphics_segments.clear();
        self.buffer_operations(|cache| {
            if is_indexed {
                let _scope =
                    crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BufUpdateIndex);
                cache.update_index_buffer();
            }
            {
                let _scope =
                    crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BufUpdateVertex);
                cache.update_vertex_buffers();
            }
            cache.update_transform_feedback_buffers();
            for stage in 0..NUM_STAGES as usize {
                {
                    let _scope =
                        crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BufUpdateUniform);
                    cache.update_uniform_buffers(stage);
                }
                {
                    let _scope =
                        crate::nx2_profile::Scope::new(crate::nx2_profile::Zone::BufUpdateStorage);
                    cache.update_storage_buffers(stage);
                }
                cache.update_texture_buffers(stage);
            }
            // Upstream: if (current_draw_indirect) { UpdateDrawIndirect(); }
            if cache.current_draw_indirect.is_some() {
                cache.update_draw_indirect();
            }
            cache.refresh_multi_range_segments(false);
        });
    }

    fn do_update_graphics_buffers_with_gpu_resolver<G, I, M>(
        &mut self,
        is_indexed: bool,
        gpu_to_cpu_address: &mut G,
        is_within_gpu_address_range: &mut I,
        max_continuous_range: &mut M,
    ) where
        G: FnMut(u64) -> Option<u64>,
        I: FnMut(u64) -> bool,
        M: FnMut(u64, u64) -> u64,
    {
        // Upstream `DoUpdateGraphicsBuffers` starts the draw's segment pool afresh.
        self.graphics_segments.clear();
        self.buffer_operations(|cache| {
            if is_indexed {
                cache.update_index_buffer_with_gpu_resolver(gpu_to_cpu_address);
            }
            cache.update_vertex_buffers_with_gpu_resolver(
                gpu_to_cpu_address,
                is_within_gpu_address_range,
                max_continuous_range,
            );
            cache.update_transform_feedback_buffers();
            for stage in 0..NUM_STAGES as usize {
                cache.update_uniform_buffers(stage);
                cache.update_storage_buffers(stage);
                cache.update_texture_buffers(stage);
            }
            if cache.current_draw_indirect.is_some() {
                cache.update_draw_indirect_with_gpu_resolver(gpu_to_cpu_address);
            }
            cache.refresh_multi_range_segments(false);
        });
    }

    /// Upstream: `BufferCache<P>::DoUpdateComputeBuffers`
    fn do_update_compute_buffers(&mut self) {
        self.compute_segments.clear();
        self.buffer_operations(|cache| {
            cache.update_compute_uniform_buffers();
            cache.update_compute_storage_buffers();
            cache.update_compute_texture_buffers();
            cache.refresh_multi_range_segments(true);
        });
    }

    /// Upstream: `BufferCache<P>::UpdateIndexBuffer`
    fn update_index_buffer(&mut self) {
        if self.maxwell3d().is_none() {
            return;
        }
        if !self.is_geometry_dirty(DirtyFlag::IndexBuffer) {
            return;
        }
        self.clear_geometry_dirty(DirtyFlag::IndexBuffer);

        let inline_index_size = self
            .maxwell3d()
            .expect("checked above")
            .draw_manager_state()
            .inline_index_draw_indexes
            .len() as u32;
        if inline_index_size != 0 {
            let buffer_size = inline_index_size.wrapping_add(CACHING_PAGESIZE as u32 - 1)
                & !(CACHING_PAGESIZE as u32 - 1);
            if self.inline_buffer_id == NULL_BUFFER_ID {
                self.inline_buffer_id = self.create_buffer(0, buffer_size, false);
            }
            if (self.slot_buffers[self.inline_buffer_id].size_bytes() as u32) < buffer_size {
                let old_id = self.inline_buffer_id;
                self.slot_buffers.erase(old_id);
                self.inline_buffer_id = self.create_buffer(0, buffer_size, false);
            }
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.index_buffer = Binding {
                    device_addr: 0,
                    size: inline_index_size,
                    buffer_id: self.inline_buffer_id,
                    ..NULL_BINDING
                };
            }
            return;
        }

        let index_buffer_ref = {
            let maxwell = self.maxwell3d().expect("checked above");
            let index = maxwell.draw_manager_state().index_buffer;
            let format_size_in_bytes = index.format.size_bytes() as u32;
            IndexBufferRef {
                start_address: maxwell.index_buffer_addr(),
                end_address: Maxwell3DAccess::index_buffer_addr_end(maxwell),
                count: index.count,
                first: index.first,
                format_size_in_bytes,
            }
        };

        let gpu_addr_begin = index_buffer_ref.start_address;
        let gpu_addr_end = index_buffer_ref.end_address;
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr_begin));
        let address_size = (gpu_addr_end - gpu_addr_begin) as u32;
        let draw_size = (index_buffer_ref.count + index_buffer_ref.first)
            * index_buffer_ref.format_size_in_bytes;
        let size = address_size.min(draw_size);
        if size == 0 || device_addr.is_none() {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.index_buffer = NULL_BINDING;
            }
            return;
        }
        let device_addr = device_addr.unwrap();
        let buffer_id = self.find_buffer(device_addr, size, false);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.index_buffer = Binding {
                device_addr,
                size,
                buffer_id,
                ..NULL_BINDING
            };
        }
    }

    fn update_index_buffer_with_gpu_resolver(
        &mut self,
        gpu_to_cpu_address: &mut impl FnMut(u64) -> Option<u64>,
    ) {
        if self.maxwell3d().is_none() {
            return;
        }
        if !self.is_geometry_dirty(DirtyFlag::IndexBuffer) {
            return;
        }
        self.clear_geometry_dirty(DirtyFlag::IndexBuffer);

        let inline_index_size = self
            .maxwell3d()
            .expect("checked above")
            .draw_manager_state()
            .inline_index_draw_indexes
            .len() as u32;
        if inline_index_size != 0 {
            let buffer_size = inline_index_size.wrapping_add(CACHING_PAGESIZE as u32 - 1)
                & !(CACHING_PAGESIZE as u32 - 1);
            if self.inline_buffer_id == NULL_BUFFER_ID {
                self.inline_buffer_id = self.create_buffer(0, buffer_size, false);
            }
            if (self.slot_buffers[self.inline_buffer_id].size_bytes() as u32) < buffer_size {
                let old_id = self.inline_buffer_id;
                self.slot_buffers.erase(old_id);
                self.inline_buffer_id = self.create_buffer(0, buffer_size, false);
            }
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.index_buffer = Binding {
                    device_addr: 0,
                    size: inline_index_size,
                    buffer_id: self.inline_buffer_id,
                    ..NULL_BINDING
                };
            }
            return;
        }

        let index_buffer_ref = {
            let maxwell = self.maxwell3d().expect("checked above");
            let index = maxwell.draw_manager_state().index_buffer;
            let format_size_in_bytes = index.format.size_bytes() as u32;
            IndexBufferRef {
                start_address: maxwell.index_buffer_addr(),
                end_address: Maxwell3DAccess::index_buffer_addr_end(maxwell),
                count: index.count,
                first: index.first,
                format_size_in_bytes,
            }
        };

        let gpu_addr_begin = index_buffer_ref.start_address;
        let gpu_addr_end = index_buffer_ref.end_address;
        let device_addr = gpu_to_cpu_address(gpu_addr_begin);
        let address_size = (gpu_addr_end - gpu_addr_begin) as u32;
        let draw_size = (index_buffer_ref.count + index_buffer_ref.first)
            * index_buffer_ref.format_size_in_bytes;
        let size = address_size.min(draw_size);
        if size == 0 || device_addr.is_none() {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.index_buffer = NULL_BINDING;
            }
            return;
        }
        let device_addr = device_addr.unwrap();
        let buffer_id = self.find_buffer(device_addr, size, false);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.index_buffer = Binding {
                device_addr,
                size,
                buffer_id,
                ..NULL_BINDING
            };
        }
    }

    /// Upstream: `BufferCache<P>::UpdateVertexBuffers`
    fn update_vertex_buffers(&mut self) {
        // Upstream: auto& flags = maxwell3d->dirty.flags;
        //           if (!flags[Dirty::VertexBuffers]) { return; }
        //           flags[Dirty::VertexBuffers] = false;
        if !self.is_geometry_dirty(DirtyFlag::VertexBuffers) {
            return;
        }
        self.clear_geometry_dirty(DirtyFlag::VertexBuffers);
        for index in 0..NUM_VERTEX_BUFFERS {
            self.update_vertex_buffer(index);
        }
    }

    fn update_vertex_buffers_with_gpu_resolver(
        &mut self,
        gpu_to_cpu_address: &mut impl FnMut(u64) -> Option<u64>,
        is_within_gpu_address_range: &mut impl FnMut(u64) -> bool,
        max_continuous_range: &mut impl FnMut(u64, u64) -> u64,
    ) {
        if !self.is_geometry_dirty(DirtyFlag::VertexBuffers) {
            return;
        }
        self.clear_geometry_dirty(DirtyFlag::VertexBuffers);
        for index in 0..NUM_VERTEX_BUFFERS {
            self.update_vertex_buffer_with_gpu_resolver(
                index,
                gpu_to_cpu_address,
                is_within_gpu_address_range,
                max_continuous_range,
            );
        }
    }

    fn update_vertex_buffer_with_gpu_resolver(
        &mut self,
        index: u32,
        gpu_to_cpu_address: &mut impl FnMut(u64) -> Option<u64>,
        is_within_gpu_address_range: &mut impl FnMut(u64) -> bool,
        max_continuous_range: &mut impl FnMut(u64, u64) -> u64,
    ) {
        if !self.is_geometry_dirty(DirtyFlag::VertexBuffer(index)) {
            return;
        }
        let Some((array, gpu_addr_end)) = self.maxwell3d().map(|maxwell| {
            let array = maxwell.vertex_stream_info(index);
            let native = maxwell.native_turing();
            let native_size = if native {
                maxwell.native_vertex_stream_size(index as usize)
            } else {
                0
            };
            assert!(
                !native || !array.enabled || native_size <= u64::from(u32::MAX),
                "Native vertex stream exceeds supported 32-bit buffer size"
            );
            let end = if native {
                array.address.wrapping_add(native_size)
            } else {
                maxwell.vertex_stream_limit(index).address.wrapping_add(1)
            };
            (array, end)
        }) else {
            return;
        };

        let gpu_addr_begin = array.address;
        let device_addr = gpu_to_cpu_address(gpu_addr_begin);
        let address_size = gpu_addr_end.wrapping_sub(gpu_addr_begin) as u32;
        let mut size = address_size;

        if !array.enabled || size == 0 || device_addr.is_none() {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.vertex_buffers[index as usize] = NULL_BINDING;
            }
            self.update_vertex_buffer_slot(index, NULL_BINDING);
            return;
        }

        let mib_64 = 64 * 1024 * 1024;
        if !is_within_gpu_address_range(gpu_addr_end) || size >= mib_64 {
            size = max_continuous_range(gpu_addr_begin, size as u64) as u32;
        }

        let device_addr = device_addr.unwrap();
        let buffer_id = self.find_buffer(device_addr, size, false);
        let binding = Binding {
            device_addr,
            size,
            buffer_id,
            ..NULL_BINDING
        };
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.vertex_buffers[index as usize] = binding;
        }
        self.update_vertex_buffer_slot(index, binding);
    }

    /// Upstream: `BufferCache<P>::UpdateVertexBuffer`
    fn update_vertex_buffer(&mut self, index: u32) {
        if !self.is_geometry_dirty(DirtyFlag::VertexBuffer(index)) {
            return;
        }
        let Some((array, gpu_addr_end)) = self.maxwell3d().map(|maxwell| {
            let array = maxwell.vertex_stream_info(index);
            let native = maxwell.native_turing();
            let native_size = if native {
                maxwell.native_vertex_stream_size(index as usize)
            } else {
                0
            };
            assert!(
                !native || !array.enabled || native_size <= u64::from(u32::MAX),
                "Native vertex stream exceeds supported 32-bit buffer size"
            );
            let end = if native {
                array.address.wrapping_add(native_size)
            } else {
                maxwell.vertex_stream_limit(index).address.wrapping_add(1)
            };
            (array, end)
        }) else {
            return;
        };

        let gpu_addr_begin = array.address;
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr_begin));
        let address_size = gpu_addr_end.wrapping_sub(gpu_addr_begin) as u32;
        let mut size = address_size;

        if !array.enabled || size == 0 || device_addr.is_none() {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.vertex_buffers[index as usize] = NULL_BINDING;
            }
            self.update_vertex_buffer_slot(index, NULL_BINDING);
            return;
        }

        // Upstream: if (!gpu_memory->IsWithinGPUAddressRange(gpu_addr_end) || size >= 64_MiB)
        //     size = gpu_memory->MaxContinuousRange(gpu_addr_begin, size);
        let mib_64 = 64 * 1024 * 1024;
        if let Some(ref gm) = self.gpu_memory {
            if !gm.is_within_gpu_address_range(gpu_addr_end) || size >= mib_64 {
                size = gm.max_continuous_range(gpu_addr_begin, size as u64) as u32;
            }
        }

        let device_addr = device_addr.unwrap();
        let buffer_id = self.find_buffer(device_addr, size, false);
        let binding = Binding {
            device_addr,
            size,
            buffer_id,
            ..NULL_BINDING
        };
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.vertex_buffers[index as usize] = binding;
        }
        self.update_vertex_buffer_slot(index, binding);
    }

    /// Upstream: `BufferCache<P>::UpdateDrawIndirect`
    fn update_draw_indirect(&mut self) {
        let Some(params) = self.current_draw_indirect else {
            return;
        };

        // Helper closure: translate GPU address and create binding.
        let resolve_binding = |cache: &mut Self, gpu_addr: u64, size: u64| -> Binding {
            let device_addr = cache
                .gpu_memory
                .as_ref()
                .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr));
            match device_addr {
                Some(addr) => {
                    let buffer_id = cache.find_buffer(addr, size as u32, false);
                    Binding {
                        device_addr: addr,
                        size: size as u32,
                        buffer_id,
                        ..NULL_BINDING
                    }
                }
                None => NULL_BINDING,
            }
        };

        // Upstream: if (current_draw_indirect->include_count) { update count binding }
        if params.include_count {
            let binding = resolve_binding(self, params.count_start_address, 4); // sizeof(u32)
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.count_buffer_binding = binding;
            }
        }

        let binding = resolve_binding(self, params.indirect_start_address, params.buffer_size);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.indirect_buffer_binding = binding;
        }
    }

    fn update_draw_indirect_with_gpu_resolver(
        &mut self,
        gpu_to_cpu_address: &mut impl FnMut(u64) -> Option<u64>,
    ) {
        let Some(params) = self.current_draw_indirect else {
            return;
        };

        let mut resolve_binding = |cache: &mut Self, gpu_addr: u64, size: u64| -> Binding {
            match gpu_to_cpu_address(gpu_addr) {
                Some(addr) => {
                    let buffer_id = cache.find_buffer(addr, size as u32, false);
                    Binding {
                        device_addr: addr,
                        size: size as u32,
                        buffer_id,
                        ..NULL_BINDING
                    }
                }
                None => NULL_BINDING,
            }
        };

        if params.include_count {
            let binding = resolve_binding(self, params.count_start_address, 4);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.count_buffer_binding = binding;
            }
        }

        let binding = resolve_binding(self, params.indirect_start_address, params.buffer_size);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.indirect_buffer_binding = binding;
        }
    }

    /// Upstream: `BufferCache<P>::UpdateUniformBuffers`
    fn update_uniform_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_uniform_buffer_masks[stage];

        Self::for_each_enabled_bit(mask, |idx| {
            if let Some(cs) = self.channel_caches.current_channel_state() {
                let binding = cs.uniform_buffers[stage][idx as usize];
                // If already resolved, skip.
                if binding.buffer_id.is_valid() && binding.buffer_id != NULL_BUFFER_ID {
                    return;
                }
            }

            // Mark as dirty and resolve buffer_id.
            if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
                if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                    cs.dirty_uniform_buffers[stage] |= 1u32 << idx;
                }
            }

            let (device_addr, size) = if let Some(cs) = self.channel_caches.current_channel_state()
            {
                let b = cs.uniform_buffers[stage][idx as usize];
                (b.device_addr, b.size)
            } else {
                return;
            };
            let buffer_id = self.find_buffer(device_addr, size, false);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.uniform_buffers[stage][idx as usize].buffer_id = buffer_id;
            }
        });
    }

    /// Upstream: `BufferCache<P>::UpdateStorageBuffers`
    fn update_storage_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_storage_buffers[stage];
        let written_mask = cs.written_storage_buffers[stage];

        Self::for_each_enabled_bit(mask, |idx| {
            let (device_addr, size) = if let Some(cs) = self.channel_caches.current_channel_state()
            {
                let b = cs.storage_buffers[stage][idx as usize];
                (b.device_addr, b.size)
            } else {
                return;
            };
            let buffer_id = self.find_buffer(device_addr, size, false);
            let Some(mut binding) = self
                .channel_caches
                .current_channel_state()
                .map(|cs| cs.storage_buffers[stage][idx as usize])
            else {
                return;
            };
            binding.buffer_id = buffer_id;
            let is_written = ((written_mask >> idx) & 1) != 0;
            self.resolve_multi_range_storage(&mut binding, is_written, false);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.storage_buffers[stage][idx as usize] = binding;
            }
        });
    }

    /// Upstream: `BufferCache<P>::UpdateTextureBuffers`
    fn update_texture_buffers(&mut self, stage: usize) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_texture_buffers[stage];

        Self::for_each_enabled_bit(mask, |idx| {
            let (device_addr, size) = if let Some(cs) = self.channel_caches.current_channel_state()
            {
                let b = cs.texture_buffers[stage][idx as usize];
                (b.device_addr, b.size)
            } else {
                return;
            };
            let buffer_id = self.find_buffer(device_addr, size, false);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.texture_buffers[stage][idx as usize].buffer_id = buffer_id;
            }
        });
    }

    /// Upstream: `BufferCache<P>::UpdateTransformFeedbackBuffers`
    fn update_transform_feedback_buffers(&mut self) {
        // Upstream: if (maxwell3d->regs.transform_feedback_enabled == 0) { return; }
        if !self
            .maxwell3d()
            .is_some_and(Maxwell3D::transform_feedback_enabled)
        {
            return;
        }
        for index in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS {
            self.update_transform_feedback_buffer(index);
        }
    }

    /// Upstream: `BufferCache<P>::UpdateTransformFeedbackBuffer`
    fn update_transform_feedback_buffer(&mut self, index: u32) {
        let Some(tfb_info) = self
            .maxwell3d()
            .map(|maxwell| maxwell.transform_feedback_buffer_info(index))
        else {
            return;
        };

        let gpu_addr = tfb_info.address.wrapping_add(tfb_info.start_offset as u64);
        let size = tfb_info.size as u32;
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr));

        if tfb_info.enable == 0 || size == 0 || device_addr.is_none() {
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.transform_feedback_buffers[index as usize] = NULL_BINDING;
            }
            return;
        }
        let device_addr = device_addr.unwrap();
        let buffer_id = self.find_buffer(device_addr, size, false);
        if let Some(cs) = self.channel_caches.current_channel_state_mut() {
            cs.transform_feedback_buffers[index as usize] = Binding {
                device_addr,
                size,
                buffer_id,
                ..NULL_BINDING
            };
        }
    }

    /// Upstream: `BufferCache<P>::UpdateComputeUniformBuffers`
    fn update_compute_uniform_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_uniform_buffer_mask;

        Self::for_each_enabled_bit(mask, |idx| {
            // Upstream: binding = NULL_BINDING;
            //   if (((launch_desc.const_buffer_enable_mask >> index) & 1) != 0) {
            //       const auto& cbuf = launch_desc.const_buffer_config[index];
            //       const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(cbuf.Address());
            //       if (device_addr) { binding.device_addr = *device_addr; binding.size = cbuf.size; }
            //   }
            //   binding.buffer_id = FindBuffer(binding.device_addr, binding.size);
            let cbuf = {
                let launch_desc = self
                    .kepler_compute()
                    .expect("bound BufferCache channel must own KeplerCompute")
                    .launch_description();
                if ((launch_desc.const_buffer_enable_mask >> idx) & 1) != 0 {
                    Some(launch_desc.const_buffers[idx as usize])
                } else {
                    None
                }
            };
            let mut binding = NULL_BINDING;
            if let Some(cbuf) = cbuf {
                if let Some(ref gm) = self.gpu_memory {
                    if let Some(device_addr) = gm.gpu_to_cpu_address(cbuf.address) {
                        binding.device_addr = device_addr;
                        binding.size = cbuf.size;
                    }
                }
            }
            binding.buffer_id = self.find_buffer(binding.device_addr, binding.size, false);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.compute_uniform_buffers[idx as usize] = binding;
            }
        });
    }

    /// Upstream: `BufferCache<P>::UpdateComputeStorageBuffers`
    fn update_compute_storage_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_storage_buffers;
        let written_mask = cs.written_compute_storage_buffers;

        Self::for_each_enabled_bit(mask, |idx| {
            let (device_addr, size) = if let Some(cs) = self.channel_caches.current_channel_state()
            {
                let b = cs.compute_storage_buffers[idx as usize];
                (b.device_addr, b.size)
            } else {
                return;
            };
            let buffer_id = self.find_buffer(device_addr, size, false);
            let Some(mut binding) = self
                .channel_caches
                .current_channel_state()
                .map(|cs| cs.compute_storage_buffers[idx as usize])
            else {
                return;
            };
            binding.buffer_id = buffer_id;
            let is_written = ((written_mask >> idx) & 1) != 0;
            self.resolve_multi_range_storage(&mut binding, is_written, true);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.compute_storage_buffers[idx as usize] = binding;
            }
        });
    }

    /// Upstream: `BufferCache<P>::UpdateComputeTextureBuffers`
    fn update_compute_texture_buffers(&mut self) {
        let Some(cs) = self.channel_caches.current_channel_state() else {
            return;
        };
        let mask = cs.enabled_compute_texture_buffers;

        Self::for_each_enabled_bit(mask, |idx| {
            let (device_addr, size) = if let Some(cs) = self.channel_caches.current_channel_state()
            {
                let b = cs.compute_texture_buffers[idx as usize];
                (b.device_addr, b.size)
            } else {
                return;
            };
            let buffer_id = self.find_buffer(device_addr, size, false);
            if let Some(cs) = self.channel_caches.current_channel_state_mut() {
                cs.compute_texture_buffers[idx as usize].buffer_id = buffer_id;
            }
        });
    }

    /// Mark a buffer region as GPU-written.
    ///
    /// Upstream: `BufferCache<P>::MarkWrittenBuffer`
    fn mark_written_buffer(&mut self, buffer_id: BufferId, device_addr: VAddr, size: u32, needs_sync: bool) {
        if !P::IS_OPENGL {
            let buffer = &mut self.slot_buffers[buffer_id];
            let offset = device_addr.wrapping_sub(buffer.cpu_addr());
            let tick = needs_sync.then(|| self.runtime.current_tick());
            buffer.mark_written_region(tick, offset, u64::from(size));
        }
        // Lichii MarkWrittenBuffer (buffer_cache.h:3286): a newer GPU write
        // keeps its range GPU-modified when earlier read downloads land.
        self.outdate_read_downloads(device_addr, u64::from(size));
        self.note_read_back_write(device_addr, u64::from(size));
        self.memory_tracker
            .mark_region_as_gpu_modified(device_addr, size as u64);
        self.gpu_modified_ranges.add(device_addr, size as usize);
        // Lichii MarkWrittenBuffer (buffer_cache.h:3297).
        crate::nx2::nx2_mark_gpu_written(device_addr, u64::from(size));
        self.queue_fence_download(device_addr, size as u64);
        // Lichii MarkWrittenBuffer (commit 8f1435f8db).
        self.nx2_note_list_write(buffer_id, device_addr, u64::from(size));
    }

    /// Switch 2 GPU-written command lists (nx2.rs, `G_NX2_COMMAND_LIST_PAGES`).
    /// While collecting (a compute dispatch or a DMA copy being recorded),
    /// writes to command list pages are noted; `nx2_copy_list_pages` then
    /// records copies of those pages into host memory after the work.
    ///
    /// Lichii `BufferCache::Nx2CollectListCopies` (commit 8f1435f8db,
    /// buffer_cache_base.h).
    pub fn nx2_collect_list_copies(&mut self, collect: bool) {
        self.nx2_collect_list_copies = collect;
        if !collect {
            self.nx2_list_copy_requests.clear();
        }
    }

    /// Counts a GPU write to the command list pages in the range (making
    /// their copies stale) and, while collecting, asks for new copies.
    ///
    /// Lichii `BufferCache::Nx2NoteListWrite` (commit 8f1435f8db,
    /// buffer_cache.h).
    fn nx2_note_list_write(&mut self, buffer_id: BufferId, device_addr: VAddr, size: u64) {
        if P::IS_OPENGL || size == 0
            || !crate::nx2::G_NX2_HAS_COMMAND_LIST_PAGES.load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        let page_bits = crate::nx2::NX2_WRITTEN_PAGE_BITS;
        let words = crate::nx2::G_NX2_COMMAND_LIST_PAGES.len() as u64;
        let last = ((device_addr + size - 1) >> page_bits).min(words * 64 - 1);
        let mut page = device_addr >> page_bits;
        while page <= last {
            // Storage buffers can be large: skip 64 pages at a time where none is a list page.
            let word = crate::nx2::G_NX2_COMMAND_LIST_PAGES[(page / 64) as usize]
                .load(std::sync::atomic::Ordering::Relaxed) >> (page % 64);
            if word == 0 {
                page = (page / 64 + 1) * 64;
                continue;
            }
            if word & 1 != 0 {
                let page_addr = page << page_bits;
                {
                    let mut pages = self.nx2_list_pages.lock().unwrap();
                    let entry = pages.entry(page_addr).or_default();
                    entry.writes += 1;
                    if !self.nx2_collect_list_copies && !entry.draw_written {
                        entry.draw_written = true;
                        log::info!("Command list page {page_addr:#x} is written by draws too: its lists drain the split");
                    }
                }
                if self.nx2_collect_list_copies {
                    self.nx2_list_copy_requests.push((buffer_id, page_addr));
                }
            }
            page += 1;
        }
    }

    /// Records the copies the writes noted while collecting asked for, into
    /// host memory. True when it recorded copies, which the GPU completes at
    /// `tick` (the caller submits).
    ///
    /// Lichii `BufferCache::Nx2CopyListPages` (commit 8f1435f8db, buffer_cache.h).
    pub fn nx2_copy_list_pages(&mut self, tick: u64) -> bool {
        if P::IS_OPENGL || self.nx2_list_copy_requests.is_empty() {
            return false;
        }
        self.nx2_list_copy_requests.sort_by_key(|&(_, page)| page);
        let page_size: VAddr = 1 << crate::nx2::NX2_WRITTEN_PAGE_BITS;
        let mut recorded = false;
        let mut requests = std::mem::take(&mut self.nx2_list_copy_requests);
        for i in 0..requests.len() {
            let (buffer_id, page) = requests[i];
            if i + 1 < requests.len() && requests[i + 1].1 == page {
                continue;
            }
            let (begin, end) = {
                let buffer = &self.slot_buffers[buffer_id];
                let begin = page.max(buffer.cpu_addr());
                let end = (page + page_size).min(buffer.cpu_addr() + buffer.size_bytes() as u64);
                (begin, end)
            };
            if begin >= end {
                continue;
            }
            let staging = self.runtime.download_staging_buffer(page_size, true);
            let src_offset = self.slot_buffers[buffer_id].offset(begin) as u64;
            let copy = BufferCopy {
                src_offset,
                dst_offset: staging.offset() + (begin - page),
                size: end - begin,
            };
            self.slot_buffers[buffer_id].mark_usage(copy.src_offset, copy.size);
            self.runtime.copy_buffer_to_staging(&staging, &self.slot_buffers[buffer_id],
                std::slice::from_ref(&copy), true);
            recorded = true;
            let mut pages = self.nx2_list_pages.lock().unwrap();
            let entry = pages.entry(page).or_default();
            if let Some(old) = entry.copy.take() {
                self.nx2_retired_list_copies.push((entry.copy_tick, old));
            }
            entry.copy = Some(staging);
            entry.copy_writes = entry.writes;
            entry.copy_tick = tick;
            entry.copy_begin = (begin - page) as u32;
            entry.copy_end = (end - page) as u32;
        }
        // The request vector keeps its capacity for the next dispatch.
        requests.clear();
        self.nx2_list_copy_requests = requests;
        let mut retired = std::mem::take(&mut self.nx2_retired_list_copies);
        retired.retain_mut(|(retired_tick, copy)| {
            if !self.runtime.is_free(*retired_tick) {
                return true;
            }
            self.runtime.free_deferred_staging_buffer(copy);
            false
        });
        self.nx2_retired_list_copies = retired;
        recorded
    }

    /// Front thread: `Synced` when guest memory holds the page `device_addr`
    /// lies in (flushed and written by no GPU work since), else `Copied` with
    /// `out` filled from the copy of its last write once the GPU is done with
    /// it. `Unknown` otherwise: the caller drains and flushes.
    ///
    /// Lichii `BufferCache::Nx2ReadListCopy` (commit 8f1435f8db, buffer_cache.h).
    /// `&self`: the front reads only the copies, under their own lock, and
    /// asks the runtime about ticks through its thread-safe `&self` calls.
    pub fn nx2_read_list_copy(&self, device_addr: VAddr, out: &mut [u8]) -> Nx2ListRead {
        if P::IS_OPENGL {
            return Nx2ListRead::Unknown;
        }
        let page_size: VAddr = 1 << crate::nx2::NX2_WRITTEN_PAGE_BITS;
        let page = device_addr & !(page_size - 1);
        let offset = device_addr - page;
        let len = out.len() as u64;
        if offset + len > page_size {
            return Nx2ListRead::Unknown;
        }
        let current = |entry: &Nx2ListPage<P::AsyncBuffer>| {
            entry.copy.is_some() && !entry.draw_written && entry.copy_writes == entry.writes
                && offset >= u64::from(entry.copy_begin)
                && offset + len <= u64::from(entry.copy_end)
        };
        let read = |entry: &Nx2ListPage<P::AsyncBuffer>, out: &mut [u8]| {
            let copy = entry.copy.as_ref().expect("current copy");
            out.copy_from_slice(&copy.mapped_span()[offset as usize..(offset + len) as usize]);
        };
        let (tick, writes) = {
            let pages = self.nx2_list_pages.lock().unwrap();
            let Some(entry) = pages.get(&page) else {
                return Nx2ListRead::Unknown;
            };
            // Pages the CPU writes the lists of (GPU-written once, long before) stay synced.
            if !entry.draw_written && entry.synced_writes == entry.writes {
                return Nx2ListRead::Synced;
            }
            if !current(entry) {
                return Nx2ListRead::Unknown;
            }
            // The lists after the first of a batch find the copy done: read it at once.
            if self.runtime.is_tick_free(entry.copy_tick) {
                read(entry, out);
                return Nx2ListRead::Copied;
            }
            (entry.copy_tick, entry.copy_writes)
        };
        // Submitted with the work that wrote the page (nx2_copy_list_pages's caller flushes).
        self.runtime.wait_submitted_tick(tick);
        let pages = self.nx2_list_pages.lock().unwrap();
        let Some(entry) = pages.get(&page) else {
            return Nx2ListRead::Unknown;
        };
        if !current(entry) || entry.copy_tick != tick || entry.copy_writes != writes {
            return Nx2ListRead::Unknown;
        }
        read(entry, out);
        Nx2ListRead::Copied
    }

    /// Front thread, the split drained: the command list page was flushed to
    /// guest memory. Lichii `BufferCache::Nx2NoteListSynced` (commit 8f1435f8db).
    pub fn nx2_note_list_synced(&self, page: VAddr) {
        if P::IS_OPENGL {
            return;
        }
        let mut pages = self.nx2_list_pages.lock().unwrap();
        let entry = pages.entry(page).or_default();
        entry.synced_writes = entry.writes;
    }

    /// CPU and inline writes: they reach guest memory, so a synced page stays
    /// synced, but its copy no longer holds the page.
    ///
    /// Lichii `BufferCache::Nx2NoteListHostWrite` (commit 8f1435f8db).
    pub fn nx2_note_list_host_write(&self, device_addr: VAddr, size: u64) {
        if P::IS_OPENGL || size == 0
            || !crate::nx2::G_NX2_HAS_COMMAND_LIST_PAGES.load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        let page_bits = crate::nx2::NX2_WRITTEN_PAGE_BITS;
        let words = crate::nx2::G_NX2_COMMAND_LIST_PAGES.len() as u64;
        let last = ((device_addr + size - 1) >> page_bits).min(words * 64 - 1);
        for page in (device_addr >> page_bits)..=last {
            if (crate::nx2::G_NX2_COMMAND_LIST_PAGES[(page / 64) as usize]
                .load(std::sync::atomic::Ordering::Relaxed) >> (page % 64)) & 1 == 0
            {
                continue;
            }
            let mut pages = self.nx2_list_pages.lock().unwrap();
            let Some(entry) = pages.get_mut(&(page << page_bits)) else {
                continue;
            };
            let synced = entry.synced_writes == entry.writes;
            entry.writes += 1;
            if synced {
                entry.synced_writes = entry.writes;
            }
        }
    }

    /// Whether constant buffer data written to `[device_addr, device_addr +
    /// size)` needs buffer cache work (`write_memory`). Pages no upload ever
    /// left CPU-modified, and no GPU write reached, hold nothing the cache
    /// would change: uniform buffers streamed from guest memory read the new
    /// data at their next bind, and a cached buffer over them uploads them
    /// when it is next synchronized. Any thread, without the cache lock.
    ///
    /// Lichii `BufferCache::ConstantDataReachesBuffers`
    /// (buffer_cache.h:1773-1795), absent from Eden. Its command list page
    /// (`Nx2IsCommandListPage`, host copies of command lists the front reads)
    /// and repacked vertex buffer (`AnyVertexRepacked`) terms have no ruzu
    /// counterpart: ruzu neither copies command lists nor repacks vertex
    /// buffers.
    pub fn constant_data_reaches_buffers(&self, device_addr: VAddr, size: u64) -> bool {
        self.memory_tracker
            .is_region_ever_synchronized(device_addr, size)
            || crate::nx2::nx2_may_be_gpu_written(device_addr, size)
    }

    /// Find or create a buffer covering `[device_addr, device_addr+size)`.
    ///
    /// Upstream: `BufferCache<P>::FindBuffer`
    fn find_buffer(&mut self, device_addr: VAddr, size: u32, sparse_compatible: bool) -> BufferId {
        if device_addr == 0 {
            return NULL_BUFFER_ID;
        }
        let page = device_addr >> CACHING_PAGEBITS;
        let buffer_id = self.page_table[page as usize];
        if !buffer_id.is_valid() {
            return self.create_buffer(device_addr, size, sparse_compatible);
        }
        if self.slot_buffers[buffer_id].is_in_bounds(device_addr, size as u64) {
            let should_sync = common::settings::is_gpu_fence_behavior_accurate_published();
            if should_sync {
                self.synchronize_buffer_writes(buffer_id);
            }
            let buffer = &self.slot_buffers[buffer_id];
            // Upstream: `if constexpr (requires { buffer.IsSparseCompatible(); })`.
            let usable = !(sparse_compatible && !buffer.is_sparse_compatible());
            if usable {
                return buffer_id;
            }
        }
        self.create_buffer(device_addr, size, sparse_compatible)
    }

    /// Port of `BufferCache<P>::SynchronizeBufferWrites`.
    fn synchronize_buffer_writes(&mut self, buffer_id: BufferId) {
        if P::IS_OPENGL {
            return;
        }
        let buffer_tick = self.slot_buffers[buffer_id].write_tick();
        if !self.runtime.is_free(buffer_tick) {
            self.runtime.wait(buffer_tick);
        }
    }

    /// Collect all buffers that overlap `[device_addr, device_addr+wanted_size)`.
    ///
    /// Upstream: `BufferCache<P>::ResolveOverlaps`
    fn resolve_overlaps(&mut self, device_addr: VAddr, wanted_size: u32) -> OverlapResult {
        let mut overlap_ids: SmallVec<[BufferId; 16]> = SmallVec::new();
        let mut begin = device_addr;
        let mut end = device_addr.wrapping_add(wanted_size as u64);

        let max_page: u64 = 1u64 << AS_BITS;

        let expand_begin = |begin: &mut u64, addr: &mut u64, add_value: u64| {
            let min_page = CACHING_PAGESIZE + DEVICE_PAGESIZE;
            if add_value > begin.wrapping_sub(min_page) {
                *begin = min_page;
                *addr = DEVICE_PAGESIZE;
            } else {
                *begin = begin.wrapping_sub(add_value);
                *addr = begin.wrapping_sub(CACHING_PAGESIZE);
            }
        };

        let expand_end = |end: &mut u64, add_value: u64| {
            if add_value > max_page.wrapping_sub(*end) {
                *end = max_page;
            } else {
                *end = end.wrapping_add(add_value);
            }
        };

        if begin == 0 {
            return OverlapResult {
                ids: overlap_ids,
                begin,
                end,
                has_stream_leap: false,
            };
        }

        let mut stream_score: i32 = 0;
        let mut has_stream_leap = false;
        let mut scan_addr = device_addr;

        loop {
            if scan_addr >> CACHING_PAGEBITS >= div_ceil(end, CACHING_PAGESIZE) {
                break;
            }

            let overlap_id = self.page_table[(scan_addr >> CACHING_PAGEBITS) as usize];
            if overlap_id.is_valid() && !self.slot_buffers[overlap_id].is_picked() {
                overlap_ids.push(overlap_id);
                self.slot_buffers[overlap_id].pick();

                let overlap_device_addr = self.slot_buffers[overlap_id].cpu_addr();
                let expands_left = overlap_device_addr < begin;
                if expands_left {
                    begin = overlap_device_addr;
                }
                let overlap_end = overlap_device_addr
                    .wrapping_add(self.slot_buffers[overlap_id].size_bytes() as u64);
                let expands_right = overlap_end > end;
                if expands_right {
                    end = overlap_end;
                }

                stream_score += self.slot_buffers[overlap_id].stream_score();
                if stream_score > STREAM_LEAP_THRESHOLD && !has_stream_leap {
                    has_stream_leap = true;
                    if expands_right {
                        // Upstream mutates the loop's `device_addr` here. The
                        // following loop increment then resumes at `begin`,
                        // rescanning the newly included left-hand range so
                        // every old buffer in it is joined into the expanded
                        // stream buffer.
                        expand_begin(&mut begin, &mut scan_addr, CACHING_PAGESIZE * 128);
                    }
                    if expands_left {
                        expand_end(&mut end, CACHING_PAGESIZE * 128);
                    }
                }
            }

            scan_addr = scan_addr.wrapping_add(CACHING_PAGESIZE);
        }

        OverlapResult {
            ids: overlap_ids,
            begin,
            end,
            has_stream_leap,
        }
    }

    /// Copy an overlapping buffer into `new_buffer_id` and delete the overlap.
    ///
    /// Upstream: `BufferCache<P>::JoinOverlap`
    ///
    fn join_overlap(
        &mut self,
        new_buffer_id: BufferId,
        overlap_id: BufferId,
        accumulate_stream_score: bool,
    ) {
        if accumulate_stream_score {
            let score = self.slot_buffers[overlap_id].stream_score() + 1;
            self.slot_buffers[new_buffer_id].increase_stream_score(score);
        }

        // Copy data from the overlap buffer into the new buffer.
        let overlap_start = self.slot_buffers[overlap_id].cpu_addr();
        let overlap_size = self.slot_buffers[overlap_id].size_bytes() as u64;
        let new_start = self.slot_buffers[new_buffer_id].cpu_addr();
        let dst_offset = overlap_start.wrapping_sub(new_start);
        let copies = [BufferCopy {
            src_offset: 0,
            dst_offset,
            size: overlap_size,
        }];
        self.slot_buffers[new_buffer_id].mark_usage(dst_offset, overlap_size);
        self.runtime.copy_buffer(
            &self.slot_buffers[new_buffer_id],
            &self.slot_buffers[overlap_id],
            &copies,
            true,
            false,
        );
        self.delete_buffer(overlap_id, true);
    }

    /// Allocate a new buffer that covers `[device_addr, device_addr+wanted_size)`,
    /// merging any overlapping buffers.
    ///
    /// Upstream: `BufferCache<P>::CreateBuffer`
    ///
    fn create_buffer(
        &mut self,
        device_addr: VAddr,
        wanted_size: u32,
        sparse_compatible: bool,
    ) -> BufferId {
        // Align start and end to caching page boundaries.
        let device_addr_end = device_addr
            .wrapping_add(wanted_size as u64)
            .wrapping_add(CACHING_PAGESIZE - 1)
            & !(CACHING_PAGESIZE - 1);
        let device_addr = device_addr & !(CACHING_PAGESIZE - 1);
        let wanted_size = device_addr_end.wrapping_sub(device_addr) as u32;

        let overlap = self.resolve_overlaps(device_addr, wanted_size);
        let size = overlap.end.wrapping_sub(overlap.begin) as u32;

        let new_buffer =
            P::Buffer::new(&mut self.runtime, overlap.begin, size as u64, sparse_compatible);

        let new_buffer_id = self.slot_buffers.insert(new_buffer);
        self.runtime
            .clear_buffer(&self.slot_buffers[new_buffer_id], 0, size as u64, 0);
        self.slot_buffers[new_buffer_id].mark_usage(0, size as u64);

        let overlap_ids = overlap.ids.clone();
        let has_stream_leap = overlap.has_stream_leap;
        for overlap_id in overlap_ids {
            self.join_overlap(new_buffer_id, overlap_id, !has_stream_leap);
        }

        self.register(new_buffer_id);
        self.touch_buffer(new_buffer_id);
        new_buffer_id
    }

    /// Register a buffer in the page table and update memory accounting.
    ///
    /// Upstream: `BufferCache<P>::Register`
    fn register(&mut self, buffer_id: BufferId) {
        self.change_register(buffer_id, true);
    }

    /// Unregister a buffer from the page table and update memory accounting.
    ///
    /// Upstream: `BufferCache<P>::Unregister`
    fn unregister(&mut self, buffer_id: BufferId) {
        self.change_register(buffer_id, false);
    }

    /// Insert or remove a buffer from the page table.
    ///
    /// Upstream: `BufferCache<P>::ChangeRegister<insert>`
    fn change_register(&mut self, buffer_id: BufferId, insert: bool) {
        let (device_addr_begin, size) = {
            let buffer = &self.slot_buffers[buffer_id];
            (buffer.cpu_addr(), buffer.size_bytes())
        };

        if insert {
            let aligned = size.wrapping_add(1023) as u64 & !1023u64;
            self.total_used_memory = self.total_used_memory.wrapping_add(aligned);
            let lru_id = self.lru_cache.insert(buffer_id, self.frame_tick);
            self.slot_buffers[buffer_id].set_lru_id(lru_id);
        } else {
            let aligned = size.wrapping_add(1023) as u64 & !1023u64;
            self.total_used_memory = self.total_used_memory.wrapping_sub(aligned);
            let lru_id = self.slot_buffers[buffer_id].get_lru_id();
            self.lru_cache.free(lru_id);
        }

        let device_addr_end = device_addr_begin.wrapping_add(size as u64);
        let page_begin = device_addr_begin / CACHING_PAGESIZE;
        let page_end = div_ceil(device_addr_end, CACHING_PAGESIZE);

        for page in page_begin..page_end {
            if insert {
                self.page_table[page as usize] = buffer_id;
            } else {
                self.page_table[page as usize] = SlotId::invalid();
            }
        }
    }

    /// Update the LRU position of a buffer.
    ///
    /// Upstream: `BufferCache<P>::TouchBuffer`
    fn touch_buffer(&mut self, buffer_id: BufferId) {
        if buffer_id != NULL_BUFFER_ID && buffer_id.is_valid() {
            let lru_id = self.slot_buffers[buffer_id].get_lru_id();
            self.lru_cache.touch(lru_id, self.frame_tick);
        }
    }

    /// Synchronize CPU-modified data to the GPU buffer.
    ///
    /// Upstream: `BufferCache<P>::SynchronizeBuffer`
    ///
    /// Returns `true` if no upload was needed (region was already clean).
    fn synchronize_buffer(&mut self, buffer_id: BufferId, device_addr: VAddr, size: u32) -> bool {
        self.upload_copies.clear();
        let mut total_size_bytes: u64 = 0;
        let mut largest_copy: u64 = 0;

        let buffer_start = self.slot_buffers[buffer_id].cpu_addr_cached;

        let upload_copies = &mut self.upload_copies;
        let gpu_modified_ranges = &self.gpu_modified_ranges;
        let mut add_upload = |start: VAddr, end: VAddr| {
            if start == end {
                return;
            }
            let range_size = end - start;
            upload_copies.push(BufferCopy {
                src_offset: total_size_bytes,
                dst_offset: start - buffer_start,
                size: range_size,
            });
            total_size_bytes += range_size;
            largest_copy = largest_copy.max(range_size);
        };
        // Lichii SynchronizeBuffer (buffer_cache.h:3772-3790): an upload over a
        // clean word of the tracker finds and changes nothing, so walk only the
        // dirty ones (ForEachDirtyUploadRange). Lichii's EDEN_NX2_PERF_VERIFY
        // mode (walk every word, check the clean words) is not ported.
        self.memory_tracker.for_each_dirty_upload_range(
            device_addr,
            size as u64,
            &mut |device_addr_out, range_size| {
                let mut upload_start = device_addr_out;
                gpu_modified_ranges.for_each_in_range(device_addr_out, range_size as usize, |gpu_start, gpu_end| {
                    add_upload(upload_start, gpu_start);
                    upload_start = gpu_end;
                });
                add_upload(upload_start, device_addr_out + range_size);
            },
        );

        if total_size_bytes == 0 {
            return true;
        }

        let mut upload_copies = std::mem::take(&mut self.upload_copies);
        self.upload_memory(
            buffer_id,
            total_size_bytes,
            largest_copy,
            &mut upload_copies,
        );
        self.upload_copies = upload_copies;
        self.any_buffer_uploaded = true;
        false
    }

    /// Upload CPU data to a GPU buffer.
    ///
    /// Upstream: `BufferCache<P>::UploadMemory`
    fn upload_memory(
        &mut self,
        buffer_id: BufferId,
        total_size_bytes: u64,
        largest_copy: u64,
        copies: &mut [BufferCopy],
    ) {
        if P::USE_MEMORY_MAPS_FOR_UPLOADS {
            self.mapped_upload_memory(buffer_id, total_size_bytes, copies);
        } else {
            self.immediate_upload_memory(buffer_id, largest_copy, copies);
        }
    }

    /// Upload memory via direct buffer writes.
    ///
    /// Upstream: `BufferCache<P>::ImmediateUploadMemory`
    fn immediate_upload_memory(
        &mut self,
        _buffer_id: BufferId,
        largest_copy: u64,
        copies: &[BufferCopy],
    ) {
        if P::USE_MEMORY_MAPS_FOR_UPLOADS {
            return; // This path is only for the non-memory-map case.
        }
        if self.device_memory.is_none() {
            return;
        }
        for copy in copies {
            let device_addr = self.slot_buffers[_buffer_id].cpu_addr() + copy.dst_offset;
            if Self::is_range_granular(device_addr, copy.size as usize) {
                if let Some(ptr) = self
                    .device_memory
                    .as_ref()
                    .and_then(|dm| dm.get_pointer(device_addr))
                {
                    let upload_span =
                        unsafe { std::slice::from_raw_parts(ptr, copy.size as usize) };
                    self.slot_buffers[_buffer_id].immediate_upload(copy.dst_offset, upload_span);
                } else {
                    // Eden leaves `upload_span` empty when a granular range has
                    // no direct pointer, then performs the same empty upload.
                    self.slot_buffers[_buffer_id].immediate_upload(copy.dst_offset, &[]);
                }
                continue;
            }
            if let Some(ref dm) = self.device_memory {
                let immediate_buffer =
                    Self::immediate_buffer(&mut self.immediate_buffer_alloc, largest_copy as usize);
                dm.read_block_unsafe(device_addr, &mut immediate_buffer[..copy.size as usize]);
                self.slot_buffers[_buffer_id]
                    .immediate_upload(copy.dst_offset, &immediate_buffer[..copy.size as usize]);
            }
        }
    }

    /// Upload memory via staging buffer.
    ///
    /// Upstream: `BufferCache<P>::MappedUploadMemory`
    fn mapped_upload_memory(
        &mut self,
        buffer_id: BufferId,
        total_size_bytes: u64,
        copies: &mut [BufferCopy],
    ) {
        if !P::USE_MEMORY_MAPS {
            return;
        }
        let mut staging = self.runtime.upload_staging_buffer(total_size_bytes);
        for copy in copies.iter_mut() {
            let device_addr = self.slot_buffers[buffer_id].cpu_addr() + copy.dst_offset;
            if let Some(ref dm) = self.device_memory {
                let src_start = copy.src_offset as usize;
                let src_end = src_start + copy.size as usize;
                let mapped_span = staging.mapped_span_mut();
                dm.read_block_unsafe(device_addr, &mut mapped_span[src_start..src_end]);
            }
            copy.src_offset += staging.offset();
        }
        let can_reorder = self
            .runtime
            .can_reorder_upload(&self.slot_buffers[buffer_id], copies);
        self.runtime.copy_buffer_from_staging(
            &self.slot_buffers[buffer_id],
            &staging,
            copies,
            true,
            can_reorder,
        );
    }

    /// Download buffer memory back to the CPU (full buffer).
    ///
    /// Upstream: `BufferCache<P>::DownloadBufferMemory(Buffer&)`
    fn download_buffer_memory(&mut self, buffer_id: BufferId) {
        let (cpu_addr, size_bytes) = {
            let b = &self.slot_buffers[buffer_id];
            (b.cpu_addr(), b.size_bytes() as u64)
        };
        self.download_buffer_memory_range(buffer_id, cpu_addr, size_bytes);
    }

    /// Download a sub-range of buffer memory back to the CPU.
    ///
    /// Upstream: `BufferCache<P>::DownloadBufferMemory(Buffer&, DAddr, u64)`
    fn download_buffer_memory_range(&mut self, buffer_id: BufferId, device_addr: VAddr, size: u64) {
        // Collect the ranges that need to be downloaded via memory_tracker.
        // We split the logic into two phases to avoid the borrow conflict:
        // Phase 1: collect download ranges from memory_tracker (borrows memory_tracker).
        // Phase 2: apply range subtractions and build copy list (borrows gpu_modified_ranges).
        let buffer_addr = self.slot_buffers[buffer_id].cpu_addr();

        let mut download_ranges: SmallVec<[(VAddr, u64); 4]> = SmallVec::new();
        self.memory_tracker.for_each_download_range_and_clear(
            device_addr,
            size,
            &mut |device_addr_out: VAddr, range_size: u64| {
                download_ranges.push((device_addr_out, range_size));
            },
        );

        let mut copies: SmallVec<[BufferCopy; 1]> = SmallVec::new();
        let mut total_size_bytes: u64 = 0;
        let mut largest_copy: u64 = 0;

        for (device_addr_out, range_size) in download_ranges {
            // Iterate GPU-modified sub-ranges using RangeSet::for_each_in_range.
            let mut sub_intervals: SmallVec<[(VAddr, VAddr); 4]> = SmallVec::new();
            self.gpu_modified_ranges.for_each_in_range(
                device_addr_out,
                range_size as usize,
                |new_start, new_end| {
                    sub_intervals.push((new_start, new_end));
                },
            );

            for (new_start, new_end) in sub_intervals {
                let new_offset = new_start - buffer_addr;
                let new_size = new_end - new_start;
                copies.push(BufferCopy {
                    src_offset: new_offset,
                    dst_offset: total_size_bytes,
                    size: new_size,
                });
                constexpr_align_up(&mut total_size_bytes, new_size, 64);
                largest_copy = largest_copy.max(new_size);
            }

            // Lichii DownloadBufferMemory (buffer_cache.h:4018): this download
            // lands under the lock, newer than any read download over it.
            self.clear_replaced_download(device_addr_out, range_size);
            self.gpu_modified_ranges
                .subtract(device_addr_out, range_size as usize);
        }

        if total_size_bytes == 0 {
            return;
        }

        // Upstream: download GPU data to device memory via staging or immediate path.
        if P::USE_MEMORY_MAPS {
            // Memory-mapped download path.
            let download_staging = self
                .runtime
                .download_staging_buffer(total_size_bytes, false);
            let mut adjusted_copies = copies.clone();
            for copy in adjusted_copies.iter_mut() {
                copy.dst_offset += download_staging.offset();
                self.slot_buffers[buffer_id].mark_usage(copy.src_offset, copy.size);
            }
            self.runtime.copy_buffer_to_staging(
                &download_staging,
                &self.slot_buffers[buffer_id],
                &adjusted_copies,
                true,
            );
            self.runtime.finish();
            if let Some(ref dm) = self.device_memory {
                let mapped_memory = download_staging.mapped_span();
                for (i, copy) in adjusted_copies.iter().enumerate() {
                    let copy_device_addr =
                        self.slot_buffers[buffer_id].cpu_addr() + copies[i].src_offset;
                    let dst_offset = (copy.dst_offset - download_staging.offset()) as usize;
                    let end = dst_offset + copies[i].size as usize;
                    dm.write_block_unsafe(copy_device_addr, &mapped_memory[dst_offset..end]);
                }
            }
        } else {
            // Immediate download path.
            if let Some(ref dm) = self.device_memory {
                let immediate_buffer =
                    Self::immediate_buffer(&mut self.immediate_buffer_alloc, largest_copy as usize);
                for copy in &copies {
                    self.slot_buffers[buffer_id].immediate_download(
                        copy.src_offset,
                        &mut immediate_buffer[..copy.size as usize],
                    );
                    let copy_device_addr =
                        self.slot_buffers[buffer_id].cpu_addr() + copy.src_offset;
                    dm.write_block_unsafe(
                        copy_device_addr,
                        &immediate_buffer[..copy.size as usize],
                    );
                }
            }
        }
    }

    /// Delete a buffer, cleaning up all state that references it.
    ///
    /// Upstream: `BufferCache<P>::DeleteBuffer`
    fn delete_buffer(&mut self, buffer_id: BufferId, do_not_mark: bool) {
        self.read_trapped_ranges.subtract(self.slot_buffers[buffer_id].cpu_addr(),
            self.slot_buffers[buffer_id].size_bytes() as u64);
        // Lichii DeleteBuffer (buffer_cache.h:4147).
        self.cpu_read_ranges.subtract(self.slot_buffers[buffer_id].cpu_addr(),
            self.slot_buffers[buffer_id].size_bytes());
        // Upstream: `if constexpr (requires { runtime.OnBufferDeleted(buffer); })`.
        self.runtime.on_buffer_deleted(&self.slot_buffers[buffer_id]);
        let Some(current) = self.channel_caches.current_channel_state().map(std::ptr::from_ref) else {
            return;
        };
        let mut updated_vertex_slots: SmallVec<[(u32, Binding); NUM_VERTEX_BUFFERS as usize]> =
            SmallVec::new();
        // Slots are shared, but bindings survive a channel switch. Scrub every
        // live channel before freeing the slot, preserving its guest ranges.
        let clear_id = |id: &mut BufferId| {
            if *id == buffer_id {
                *id = NULL_BUFFER_ID;
            }
        };
        self.channel_caches.for_each_active_channel_state_mut(|cs| {
            let is_current = std::ptr::eq(current, cs);
            let mark_dirty = |flag| {
                let engine = cs.channel_info.maxwell3d as *mut Maxwell3D;
                if !engine.is_null() {
                    // SAFETY: registered channels own address-stable engines until
                    // erased; cache operations on their dirty flags are serialized.
                    unsafe { (*engine).dirty.flags[Self::geometry_dirty_flag(flag)] = true };
                }
            };
            if cs.index_buffer.buffer_id == buffer_id {
                cs.index_buffer.buffer_id = NULL_BUFFER_ID;
                mark_dirty(DirtyFlag::IndexBuffer);
            }
            for (index, binding) in cs.vertex_buffers.iter_mut().enumerate() {
                if binding.buffer_id == buffer_id {
                    binding.buffer_id = NULL_BUFFER_ID;
                    mark_dirty(DirtyFlag::VertexBuffers);
                    mark_dirty(DirtyFlag::VertexBuffer(index as u32));
                    if is_current {
                        updated_vertex_slots.push((index as u32, *binding));
                    }
                }
            }
            for binding in cs.uniform_buffers.iter_mut().flatten()
                .chain(cs.storage_buffers.iter_mut().flatten())
                .chain(&mut cs.transform_feedback_buffers)
                .chain(&mut cs.compute_uniform_buffers)
                .chain(&mut cs.compute_storage_buffers)
            {
                clear_id(&mut binding.buffer_id);
            }
            for binding in cs.texture_buffers.iter_mut().flatten()
                .chain(&mut cs.compute_texture_buffers)
            {
                clear_id(&mut binding.buffer_id);
            }
            clear_id(&mut cs.count_buffer_binding.buffer_id);
            clear_id(&mut cs.indirect_buffer_binding.buffer_id);
            if P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS {
                cs.dirty_uniform_buffers.fill(!0u32);
                cs.uniform_buffer_binding_sizes.fill([0; NUM_GRAPHICS_UNIFORM_BUFFERS as usize]);
            }
            cs.has_deleted_buffers = true;
        });
        for (index, binding) in updated_vertex_slots {
            self.update_vertex_buffer_slot(index, binding);
        }

        // Lichii (buffer_cache.h:4199-4201): a deleted or joined buffer invalidates the segment
        // references to it as well.
        super::multi_range_refresh::invalidate_multi_range_segments(&mut self.graphics_segments, buffer_id);
        super::multi_range_refresh::invalidate_multi_range_segments(&mut self.compute_segments, buffer_id);

        // Mark the whole buffer as CPU-modified to stop tracking.
        if !do_not_mark {
            let (cpu_addr, size_bytes) = {
                let b = &self.slot_buffers[buffer_id];
                (b.cpu_addr(), b.size_bytes() as u64)
            };
            self.memory_tracker
                .mark_region_as_cpu_modified(cpu_addr, size_bytes);
        }

        self.unregister(buffer_id);
        let buffer = self.slot_buffers.take(buffer_id);
        self.delayed_destruction_ring.push(buffer);
    }

    /// Build a storage buffer binding from a GPU virtual SSBO address.
    ///
    /// Upstream: `BufferCache<P>::StorageBufferBinding`
    fn storage_buffer_binding(&self, ssbo_addr: u64, cbuf_index: u32, is_written: bool,
        native_pointer: bool, table_pointer: bool, compute: bool) -> Binding {
        let Some(ref gm) = self.gpu_memory else {
            log::warn!(
                "storage_buffer_binding: gpu_memory not available for cbuf_index {}",
                cbuf_index
            );
            return NULL_BINDING;
        };

        let read_u64 = |gpu_addr: u64| -> Option<u64> {
            if let (Some(device_addr), Some(device_memory)) =
                (gm.gpu_to_cpu_address(gpu_addr), self.device_memory.as_ref())
            {
                let mut buf = [0u8; 8];
                device_memory.read_block_unsafe(device_addr, &mut buf);
                return Some(u64::from_le_bytes(buf));
            }
            gm.read_u64(gpu_addr)
        };
        let read_u32 = |gpu_addr: u64| -> Option<u32> {
            if let (Some(device_addr), Some(device_memory)) =
                (gm.gpu_to_cpu_address(gpu_addr), self.device_memory.as_ref())
            {
                let mut buf = [0u8; 4];
                device_memory.read_block_unsafe(device_addr, &mut buf);
                return Some(u32::from_le_bytes(buf));
            }
            gm.read_u32(gpu_addr)
        };

        // Lichii's binding cache (buffer_cache.h:4266-4302, 4409-4410): a draw binds the same
        // pointers as the last one, and a binding only changes with the pointer, the word after
        // it, the page table or the binding kind. Native tables bind hundreds of MiB, and
        // computing their size walks the page table.
        let cache_key = gm.map_serial().and_then(|serial| {
            let gpu_addr = read_u64(ssbo_addr)?;
            if gpu_addr == 0 {
                return None;
            }
            let reads_size_word = !(table_pointer && !is_written)
                && (!native_pointer || (compute && !is_written));
            let next_qword = if reads_size_word {
                read_u64(ssbo_addr.wrapping_add(8)).unwrap_or(0)
            } else {
                0
            };
            Some(StorageBindingKey {
                owner: gm.get_id() as u64 + 1,
                gpu_addr,
                next_qword,
                serial,
                alignment: self.runtime.get_storage_buffer_alignment(),
                flags: u32::from(is_written)
                    | (u32::from(native_pointer) << 1)
                    | (u32::from(table_pointer) << 2)
                    | (u32::from(compute) << 3),
            })
        });
        if let Some(hit) = cache_key.and_then(|key| storage_binding_cache_lookup(&key)) {
            return hit;
        }
        // Upstream: const GPUVAddr gpu_addr = gpu_memory->Read<u64>(ssbo_addr);
        let binding = self.storage_buffer_binding_with_gpu_reader(
            ssbo_addr,
            cbuf_index,
            is_written,
            native_pointer,
            table_pointer,
            compute,
            |gpu_addr| gm.gpu_to_cpu_address(gpu_addr),
            |gpu_addr| gm.get_memory_layout_size(gpu_addr),
            |gpu_addr, size| gm.max_continuous_range(gpu_addr, size),
            |gpu_addr, out| match out.len() {
                4 => {
                    let Some(value) = read_u32(gpu_addr) else {
                        return false;
                    };
                    out.copy_from_slice(&value.to_le_bytes());
                    true
                }
                8 => {
                    let Some(value) = read_u64(gpu_addr) else {
                        return false;
                    };
                    out.copy_from_slice(&value.to_le_bytes());
                    true
                }
                _ => false,
            },
        );
        if let Some(key) = cache_key {
            storage_binding_cache_store(key, binding);
        }
        binding
    }

    fn storage_buffer_binding_with_gpu_reader(
        &self,
        ssbo_addr: u64,
        cbuf_index: u32,
        is_written: bool,
        native_pointer: bool,
        table_pointer: bool,
        compute: bool,
        mut gpu_to_cpu_address: impl FnMut(u64) -> Option<u64>,
        mut get_memory_layout_size: impl FnMut(u64) -> u64,
        mut max_continuous_range: impl FnMut(u64, u64) -> u64,
        mut read_block: impl FnMut(u64, &mut [u8]) -> bool,
    ) -> Binding {
        let mut gpu_addr_bytes = [0u8; 8];
        let gpu_addr = match read_block(ssbo_addr, &mut gpu_addr_bytes) {
            true => u64::from_le_bytes(gpu_addr_bytes),
            false => return NULL_BINDING,
        };
        if gpu_addr == 0 {
            return NULL_BINDING;
        }

        // Lichii StorageBufferBinding: native pointers carry no NVN size field.
        let mut size = {
            let memory_layout_size = get_memory_layout_size(gpu_addr).min(u64::from(u32::MAX)) as u32;
            let mut next_qword_bytes = [0u8; 8];
            let reads_size_word = !(table_pointer && !is_written) && (!native_pointer || (compute && !is_written));
            let next_qword = if reads_size_word && read_block(ssbo_addr.wrapping_add(8), &mut next_qword_bytes) {
                u64::from_le_bytes(next_qword_bytes)
            } else {
                0
            };
            let packed_size = next_qword as u32;
            let next_qword_is_size = (next_qword >> 32) as u32 == 0
                && packed_size != 0
                && packed_size <= memory_layout_size;
            let reach = self.runtime.get_max_storage_buffer_range().min(1 << 30);
            let limit = (reach - reach.min(64 * 1024)) as u32;
            if table_pointer && !is_written {
                memory_layout_size.min(limit)
            } else if native_pointer {
                let bare = memory_layout_size.min(8 * 1024 * 1024);
                if compute && !is_written && next_qword_is_size && packed_size > bare {
                    packed_size.min(limit)
                } else {
                    bare
                }
            } else if next_qword_is_size {
                packed_size
            } else {
                memory_layout_size.min(8 * 1024 * 1024)
            }
        };

        if (native_pointer || table_pointer) && size != 0 {
            size = max_continuous_range(gpu_addr, u64::from(size)) as u32;
        }

        // Upstream: alignment only applies to the offset of the buffer.
        let alignment = self.runtime.get_storage_buffer_alignment();
        let aligned_gpu_addr = gpu_addr & !(alignment as u64 - 1);
        let aligned_size = (gpu_addr.wrapping_sub(aligned_gpu_addr) as u32).wrapping_add(size);

        let aligned_device_addr = gpu_to_cpu_address(aligned_gpu_addr);
        if aligned_device_addr.is_none() || size == 0 {
            log::debug!(
                "storage_buffer_binding: Failed to find storage buffer for cbuf index {}: descriptor={:#x} gpu_addr={:#x} size={:#x} aligned_mapped={}",
                cbuf_index, ssbo_addr, gpu_addr, size, aligned_device_addr.is_some()
            );
            return NULL_BINDING;
        }
        let device_addr = gpu_to_cpu_address(gpu_addr);
        assert!(device_addr.is_some(),
            "Unaligned storage buffer address not found for cbuf index {}", cbuf_index);

        // Upstream: const DAddr cpu_end = Common::AlignUp(*device_addr + size, Core::DEVICE_PAGESIZE);
        let cpu_end = device_addr
            .unwrap()
            .wrapping_add(size as u64)
            .wrapping_add(DEVICE_PAGESIZE - 1)
            & !(DEVICE_PAGESIZE - 1);

        let mut binding_size = cpu_end.wrapping_sub(aligned_device_addr.unwrap()) as u32;
        if is_written {
            binding_size = aligned_size;
        }
        Binding {
            device_addr: aligned_device_addr.unwrap(),
            gpu_addr: aligned_gpu_addr,
            size: binding_size,
            buffer_id: NULL_BUFFER_ID,
            ..NULL_BINDING
        }
    }

    /// Build a texture buffer binding from a GPU virtual address.
    ///
    /// Upstream: `BufferCache<P>::GetTextureBufferBinding`
    fn get_texture_buffer_binding(
        &mut self,
        gpu_addr: u64,
        size: u32,
        format: PixelFormat,
    ) -> TextureBufferBinding {
        if size == 0 {
            return TextureBufferBinding::default();
        }
        let device_addr = self
            .gpu_memory
            .as_ref()
            .and_then(|gm| gm.gpu_to_cpu_address(gpu_addr));
        match device_addr {
            Some(addr) => TextureBufferBinding {
                device_addr: addr,
                size,
                buffer_id: NULL_BUFFER_ID,
                format,
            },
            None => TextureBufferBinding::default(),
        }
    }

    /// Get an immediate buffer slice backed by device memory at `device_addr`.
    ///
    /// Upstream: `BufferCache<P>::ImmediateBufferWithData`
    fn immediate_buffer_with_data<'a>(
        device_memory: &'a dyn DeviceMemoryAccess,
        immediate_buffer_alloc: &'a mut Vec<u8>,
        device_addr: VAddr,
        size: usize,
    ) -> &'a [u8] {
        if let Some(base_pointer) = device_memory.get_pointer(device_addr) {
            let contiguous = Self::is_range_granular(device_addr, size)
                || device_memory
                    .get_pointer(device_addr.wrapping_add(size as u64))
                    .is_some_and(|end_pointer| base_pointer.wrapping_add(size) == end_pointer);
            if contiguous {
                // SAFETY: `get_pointer` exposes the guest-memory backing for
                // this range, and the same page/continuity checks as Eden's
                // `ImmediateBufferWithData` prove all `size` bytes contiguous.
                return unsafe { std::slice::from_raw_parts(base_pointer, size) };
            }
        }
        let span = Self::immediate_buffer(immediate_buffer_alloc, size);
        device_memory.read_block_unsafe(device_addr, span);
        span
    }

    /// Resize `immediate_buffer_alloc` to `wanted_capacity` and return its full span.
    ///
    /// Upstream: `BufferCache<P>::ImmediateBuffer`
    fn immediate_buffer(immediate_buffer_alloc: &mut Vec<u8>, wanted_capacity: usize) -> &mut [u8] {
        immediate_buffer_alloc.resize(wanted_capacity, 0u8);
        immediate_buffer_alloc
    }

    /// Return true if a fast uniform buffer is currently bound at `(stage, binding_index)`.
    ///
    /// Upstream: `BufferCache<P>::HasFastUniformBufferBound`
    fn has_fast_uniform_buffer_bound(&self, stage: usize, binding_index: u32) -> bool {
        self.channel_caches
            .current_channel_state()
            .is_some_and(|cs| ((cs.fast_bound_uniform_buffers[stage] >> binding_index) & 1) != 0)
    }

    /// A write over `[device_addr, device_addr + size)` that guest memory
    /// doesn't hold yet (a DMA copy or clear, a discarded write, an inline
    /// write): lands the read downloads over it first, then drops the range
    /// from every download, as Eden's `ClearDownload` did.
    ///
    /// Lichii `BufferCache<P>::ClearDownload` (buffer_cache.h:1405-1412); the
    /// landing counter it feeds is a diagnostic and is not ported.
    fn clear_download(&mut self, device_addr: VAddr, size: u64) {
        // SAFETY: `self` is exclusively borrowed here; the pointer is only
        // reborrowed by `finish_read_downloads` for the duration of the call.
        let _ = unsafe { Self::finish_read_downloads(self as *mut Self, device_addr, size) };
        self.clear_replaced_download(device_addr, size);
    }

    /// For the callers that put the newer bytes in guest memory before a read
    /// can find them (guest CPU writes, synchronous downloads landing under
    /// the lock): takes the range out of every download, never waits.
    ///
    /// Lichii `BufferCache<P>::ClearReplacedDownload` (buffer_cache.h:1414-1431;
    /// its EDEN_NX2_READ_CHECK bookkeeping is not ported).
    fn clear_replaced_download(&mut self, device_addr: VAddr, size: u64) {
        self.clear_fence_downloads(device_addr, size);
        if !self.read_downloads.is_empty() {
            for download in self.read_downloads.iter_mut() {
                download.write_ranges.subtract(device_addr, size as usize);
                download.clean_ranges.subtract(device_addr, size as usize);
            }
            self.read_download_ranges.subtract(device_addr, size as usize);
        }
    }

    /// Remove `[base_addr, base_addr+size)` from the downloads taken at fences.
    ///
    /// Upstream: Eden `BufferCache<P>::ClearDownload`, which Lichii renamed
    /// `ClearFenceDownloads` (buffer_cache.h:1433-1442) when ClearDownload
    /// started landing read downloads.
    fn clear_fence_downloads(&mut self, base_addr: VAddr, size: u64) {
        // Upstream: async_downloads.DeleteAll(base_addr, size);
        self.async_downloads.delete_all(base_addr, size as usize);
        self.uncommitted_gpu_modified_ranges
            .subtract(base_addr, size as usize);
        for range_set in self.committed_gpu_modified_ranges.iter_mut() {
            range_set.subtract(base_addr, size as usize);
        }
    }

    /// Perform the inline memory write into the buffer cache.
    ///
    /// Upstream: `BufferCache<P>::InlineMemoryImplementation`
    fn inline_memory_implementation(
        &mut self,
        dest_address: VAddr,
        copy_size: usize,
        inlined_buffer: &[u8],
    ) {
        self.clear_download(dest_address, copy_size as u64);
        self.gpu_modified_ranges.subtract(dest_address, copy_size);

        let buffer_id = self.find_buffer(dest_address, copy_size as u32, false);
        self.synchronize_buffer(buffer_id, dest_address, copy_size as u32);

        if P::USE_MEMORY_MAPS_FOR_UPLOADS {
            let mut staging = self.runtime.upload_staging_buffer(copy_size as u64);
            let mapped_span = staging.mapped_span_mut();
            mapped_span[..copy_size].copy_from_slice(&inlined_buffer[..copy_size]);

            let offset = self.slot_buffers[buffer_id].offset(dest_address);
            let copies = [BufferCopy {
                src_offset: staging.offset(),
                dst_offset: offset as u64,
                size: copy_size as u64,
            }];
            self.runtime.copy_buffer_from_staging(
                &self.slot_buffers[buffer_id],
                &staging,
                &copies,
                true,
                false,
            );
        } else {
            let offset = self.slot_buffers[buffer_id].offset(dest_address);
            self.slot_buffers[buffer_id]
                .immediate_upload(offset as u64, &inlined_buffer[..copy_size]);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Align `total` up by `new_size` rounded to `align`.
#[inline]
fn constexpr_align_up(total: &mut u64, new_size: u64, align: u64) {
    let aligned = new_size.wrapping_add(align - 1) & !(align - 1);
    *total = total.wrapping_add(aligned);
}

// ---------------------------------------------------------------------------
// Async read-back: Lichii's read downloads (DIFF.md 2026-11-15)
// ---------------------------------------------------------------------------
//
// A guest CPU read of GPU-written buffer memory (`Gpu::on_cpu_read`) has the
// GPU thread record and submit the copies (`download_memory_for_read`) and go
// on. The reading thread waits for that submission and writes the bytes to
// guest memory (`finish_read_downloads`). Ported from Lichii
// `src/video_core/buffer_cache/buffer_cache.h` / `buffer_cache_base.h`
// (commit 0b83798bf6, "async read-back"), with its `cpu_read_ranges` and its
// early downloads (`record_early_downloads`, `note_read_back*`,
// `note_report_pending`), without its EDEN_NX2_READ_CHECK verification and its
// counters.

/// A page the guest CPU read GPU writes from. Switch 2 titles read compute
/// results back every frame, milliseconds after the dispatch that wrote them:
/// a download recorded at the read waits for all the GPU work recorded in
/// between. Pages read after each of their writes get their download recorded
/// right behind the write instead (`record_early_downloads`), which the read
/// finds landed or on its way (`get_flush_area`: in_flight).
///
/// Lichii `BufferCache<P>::ReadBackPage` (buffer_cache_base.h:1138-1150).
#[derive(Debug, Clone, Copy, Default)]
struct ReadBackPage {
    page: VAddr,
    /// read_back_reads at its last read of a write (eviction)
    last_read: u64,
    /// Writes in a row the guest read, up to EARLY_AFTER_READS
    reads: u16,
    /// GPU writes since its last read
    unread_writes: u16,
    /// A GPU write since its last read
    written: bool,
}

/// Reads of a page's writes in a row before its writes get early downloads.
const EARLY_AFTER_READS: u16 = 2;
/// Writes in a row without a read that stop them.
const MAX_UNREAD_WRITES: u16 = 4;
const MAX_READ_BACK_PAGES: usize = 64;
/// Early download bytes a frame, and early downloads not yet in guest memory:
/// past them, reads flush on demand.
const EARLY_BYTES_PER_FRAME: u64 = 1024 * 1024;
const MAX_PENDING_EARLY_DOWNLOADS: u32 = 32;

/// A query result written to guest memory later, kept while it lies on a
/// read-back page (`note_report_pending`).
///
/// Lichii `BufferCache<P>::PendingReport` (buffer_cache_base.h:1166-1171).
#[derive(Debug, Clone, Copy)]
struct PendingReport {
    addr: VAddr,
    size: u64,
    /// A GPU write over it since the report
    rewritten: bool,
}

/// A `download_memory_for_read`: its copies, and what is left of them to do
/// once the host GPU has run them.
///
/// Lichii `BufferCache<P>::ReadDownload` (buffer_cache_base.h:1121-1141; its
/// EDEN_NX2_READ_CHECK `check` member is not ported).
struct ReadDownload<A> {
    /// The submission with the copies.
    tick: u64,
    /// Its place among the read downloads recorded (`supersede_read_downloads`).
    sequence: u64,
    staging: A,
    /// src_offset: the device address copied; dst_offset: where it is in
    /// `staging`.
    copies: SmallVec<[BufferCopy; 4]>,
    /// Still to write to guest memory: a newer value there
    /// (`clear_replaced_download`) takes its bytes out. A newer GPU write
    /// doesn't: until a download of its own lands, guest memory is to hold
    /// what a synchronous flush would have left.
    write_ranges: RangeSet,
    /// No longer GPU-modified once written: a newer GPU write
    /// (`outdate_read_downloads`) or value in guest memory takes its bytes out.
    clean_ranges: RangeSet,
    /// Recorded right after a GPU write, before any read (`record_early_downloads`).
    early: bool,
}

/// Lichii `Common::RangeSet::Intersects`, which ruzu's `RangeSet` lacks.
fn range_set_intersects(set: &RangeSet, addr: u64, size: u64) -> bool {
    let mut found = false;
    set.for_each_in_range(addr, size as usize, |_, _| found = true);
    found
}

impl<P: BufferCacheParams, DT: DeviceTracker> BufferCache<P, DT> {
    /// Lichii `BufferCache<P>::SetPendingCpuWrites` (buffer_cache_base.h:447).
    pub fn set_pending_cpu_writes(&mut self, source: PendingCpuWrites) {
        self.pending_cpu_writes = Some(source);
    }

    /// `download_memory` for a guest CPU read: submits the copies without
    /// waiting for the host GPU, for `finish_read_downloads` to write to guest
    /// memory. Their ranges stay GPU-modified until then, and another read of
    /// them waits for these copies (`get_flush_area`: in_flight).
    ///
    /// Lichii `BufferCache<P>::DownloadMemoryForRead` (buffer_cache.h:574-591).
    pub fn download_memory_for_read(&mut self, device_addr: VAddr, size: u64) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            self.download_memory(device_addr, size);
            return;
        }
        self.write_completed_read_downloads();
        // Early downloads still to record are of older writes: they go first.
        self.record_early_downloads();
        // The ranges download_memory takes: the guest CPU soon reads those it
        // read before too.
        let ranges = if self.download_cpu_read_ranges {
            self.download_cpu_read_ranges = false;
            self.ranges_with_cpu_read_ranges(device_addr, size)
        } else {
            SmallVec::from_slice(&[(device_addr, size)])
        };
        self.record_read_download(&ranges, false);
    }

    /// `[(device_addr, size)]` followed by the GPU-modified parts of every
    /// `cpu_read_ranges` range, as Lichii DownloadMemory and
    /// DownloadMemoryForRead build them (buffer_cache.h:440-447, 578-587).
    fn ranges_with_cpu_read_ranges(
        &self,
        device_addr: VAddr,
        size: u64,
    ) -> SmallVec<[(VAddr, u64); 16]> {
        let mut ranges: SmallVec<[(VAddr, u64); 16]> = SmallVec::new();
        ranges.push((device_addr, size));
        self.cpu_read_ranges.for_each(|lower, upper| {
            self.gpu_modified_ranges.for_each_in_range(
                lower,
                (upper - lower) as usize,
                |start, end| ranges.push((start, end - start)),
            );
        });
        ranges
    }

    /// Records a read download of the GPU-modified bytes over `ranges` that no
    /// read download brings yet, and submits it.
    ///
    /// Lichii `BufferCache<P>::RecordReadDownload` (buffer_cache.h:593-818),
    /// without its `own` parameter (the read check's). A read's download is
    /// submitted at once; an early one goes with the GPU thread's next
    /// submission.
    fn record_read_download(&mut self, ranges: &[(VAddr, u64)], early: bool) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            return;
        }
        let mut copies: SmallVec<[(BufferId, BufferCopy); 16]> = SmallVec::new();
        let mut write_ranges = RangeSet::new();
        let mut clean_ranges = RangeSet::new();
        let mut total_size_bytes = 0u64;
        for &(range_addr, range_size) in ranges {
            let mut spans: SmallVec<[(BufferId, VAddr, VAddr, VAddr); 4]> = SmallVec::new();
            self.for_each_buffer_in_range(range_addr, range_size, |buffer_id, buffer| {
                let buffer_addr = buffer.cpu_addr();
                let begin = range_addr.max(buffer_addr);
                let end = (range_addr + range_size).min(buffer_addr + buffer.size_bytes() as u64);
                if begin < end {
                    spans.push((buffer_id, buffer_addr, begin, end));
                }
            });
            for (buffer_id, buffer_addr, begin, end) in spans {
                // The bytes download_buffer_memory_range takes, but they stay
                // GPU-modified until they are in guest memory
                // (write_read_downloads).
                let mut runs: SmallVec<[(VAddr, u64); 4]> = SmallVec::new();
                self.memory_tracker.for_each_download_range(
                    begin,
                    end - begin,
                    false,
                    &mut |run_addr, run_size| runs.push((run_addr, run_size)),
                );
                for (run_addr, run_size) in runs {
                    let mut modified: SmallVec<[(VAddr, VAddr); 4]> = SmallVec::new();
                    self.gpu_modified_ranges.for_each_in_range(
                        run_addr,
                        run_size as usize,
                        |start, range_end| modified.push((start, range_end)),
                    );
                    for (start, range_end) in modified {
                        // Without the bytes a read download already brings (an
                        // earlier one, or this one: the ranges can overlap).
                        let mut gaps: SmallVec<[(VAddr, VAddr); 8]> = SmallVec::new();
                        let mut next = start;
                        self.read_download_ranges.for_each_in_range(
                            start,
                            (range_end - start) as usize,
                            |lower, upper| {
                                if lower > next {
                                    gaps.push((next, lower));
                                }
                                next = next.max(upper);
                            },
                        );
                        if next < range_end {
                            gaps.push((next, range_end));
                        }
                        for (gap_begin, gap_end) in gaps {
                            let gap_size = gap_end - gap_begin;
                            copies.push((
                                buffer_id,
                                BufferCopy {
                                    src_offset: gap_begin - buffer_addr,
                                    dst_offset: total_size_bytes,
                                    size: gap_size,
                                },
                            ));
                            constexpr_align_up(&mut total_size_bytes, gap_size, 64);
                            write_ranges.add(gap_begin, gap_size as usize);
                            clean_ranges.add(gap_begin, gap_size as usize);
                            self.read_download_ranges.add(gap_begin, gap_size as usize);
                        }
                    }
                    // The downloads taken at fences are older: they must not
                    // land over these.
                    self.clear_fence_downloads(run_addr, run_size);
                }
            }
        }
        if copies.is_empty() {
            return;
        }
        let staging = self.runtime.download_staging_buffer(total_size_bytes, true);
        let mut download_copies: SmallVec<[BufferCopy; 4]> = SmallVec::new();
        for (buffer_id, mut copy) in copies {
            copy.dst_offset += staging.offset();
            self.slot_buffers[buffer_id].mark_usage(copy.src_offset, copy.size);
            // Mapped buffers too: the GPU thread's later work may write them
            // before the copy is read.
            self.runtime.copy_buffer_to_staging(
                &staging,
                &self.slot_buffers[buffer_id],
                std::slice::from_ref(&copy),
                true,
            );
            download_copies.push(BufferCopy {
                src_offset: self.slot_buffers[buffer_id].cpu_addr() + copy.src_offset,
                dst_offset: copy.dst_offset,
                size: copy.size,
            });
        }
        // A read waits for its copies; an early download's go with the next
        // submission.
        let tick = if early {
            self.runtime.queue_for_host_read()
        } else {
            self.runtime.submit_for_host_read()
        };
        if early {
            self.pending_early_downloads += 1;
            self.early_bytes_this_frame += total_size_bytes;
        }
        let sequence = self.read_download_sequence.fetch_add(1, Ordering::Release);
        self.read_downloads.push_back(ReadDownload {
            tick,
            sequence,
            staging,
            copies: download_copies,
            write_ranges,
            clean_ranges,
            early,
        });
        G_READ_DOWNLOADS.fetch_add(1, Ordering::Release);
    }

    /// Writes the `download_memory_for_read` copies over
    /// `[device_addr, device_addr + size)`, and those submitted before them,
    /// to guest memory, waiting for the host GPU if it must. Any thread: the
    /// reading one before it reads, the GPU's side before it writes guest
    /// memory there. Takes `mutex` itself (a caller holding it keeps it held
    /// while the host GPU finishes). Returns how long it waited for the host
    /// GPU in ns (at least 1 if it did), or `None` when no download was over
    /// the range.
    ///
    /// Lichii `BufferCache<P>::FinishReadDownloads` (buffer_cache.h:819-850).
    ///
    /// # Safety
    /// `this` must point to a live cache. It is only dereferenced with
    /// `mutex` held, except for the runtime's `wait_for_host_read`, which the
    /// Vulkan runtime serves from its scheduler's master semaphore alone. As
    /// for every other cross-thread entry of this cache (`get_flush_area`,
    /// `on_cpu_write`), the cache is reached through a raw pointer rather
    /// than a `&mut` held across the unlocked wait.
    pub unsafe fn finish_read_downloads(
        this: *mut Self,
        device_addr: VAddr,
        size: u64,
    ) -> Option<u64> {
        if P::IS_OPENGL {
            return None;
        }
        let mutex = Arc::clone(unsafe { &(*this).mutex });
        let mut lock = mutex.lock();
        // The newest one over the range: those before it are written first.
        let tick = {
            let cache = unsafe { &*this };
            let mut tick = None;
            for download in &cache.read_downloads {
                if range_set_intersects(&download.write_ranges, device_addr, size) {
                    tick = Some(download.tick);
                }
            }
            tick
        }?;
        let mut waited = 0u64;
        if !unsafe { (*this).runtime.is_free(tick) } {
            drop(lock);
            let wait_start = std::time::Instant::now();
            unsafe { (*this).runtime.wait_for_host_read(tick) };
            waited = (wait_start.elapsed().as_nanos() as u64).max(1);
            lock = mutex.lock();
        }
        unsafe { (*this).write_read_downloads(tick) };
        drop(lock);
        Some(waited)
    }

    /// A GPU write into the buffers over `[device_addr, device_addr + size)`,
    /// after the read downloads taken so far: they still write their older
    /// bytes to guest memory, as synchronous ones would have, but a later read
    /// takes the range again. `mark_written_buffer` does this for the writes it
    /// records; the query cache's copies of its results call it themselves.
    ///
    /// Lichii `BufferCache<P>::OutdateReadDownloads` (buffer_cache.h:852-869).
    pub fn outdate_read_downloads(&mut self, device_addr: VAddr, size: u64) {
        // The bytes stay GPU-modified when the downloads land, so a later read
        // downloads them.
        if !self.read_downloads.is_empty() {
            for download in self.read_downloads.iter_mut() {
                download.clean_ranges.subtract(device_addr, size as usize);
            }
            self.read_download_ranges.subtract(device_addr, size as usize);
        }
    }

    /// A write to guest memory from the GPU's side over the range is about to
    /// be stored: the read downloads recorded before it must not land their
    /// older bytes over it (`write_ranges`), but still clean those bytes when
    /// they land (`clean_ranges` kept), which leaves guest memory and the
    /// GPU-modified ranges as Lichii's `FinishReadDownloads` followed by the
    /// write does. Returns once the write may be stored. Any thread, without
    /// the cache's lock: it only publishes the write
    /// (`apply_superseding_writes` takes it inside the next landing) and waits
    /// for a landing under way over it (`DownloadLanding::r#await`), as a
    /// guest CPU write does. Either that landing's look finds the write, or
    /// the write finds the landing and is stored after it.
    ///
    /// ruzu-specific replacement of the `FinishRead` that Lichii's
    /// `MemoryManager::FinishReadsBefore` and `QueryCacheBase::FinishReads`
    /// call (DIFF.md 2026-11-15): their ruzu callers hold the memory
    /// manager's `ParkingLotMutex`, and taking this cache's lock there
    /// deadlocked.
    pub fn supersede_read_downloads(&self, device_addr: VAddr, size: u64) {
        if !crate::rasterizer_download_area::read_downloads_may_cover(device_addr, size) {
            return;
        }
        let sequence = self.read_download_sequence.load(Ordering::Acquire);
        {
            let mut writes = self
                .superseding_writes
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Constant buffer data and inline uploads arrive as runs of adjacent writes, each one
            // passing `read_downloads_may_cover` while a download is pending (tens of thousands
            // a frame on the NX2 title used for measurement). A write that continues the last
            // one, recorded after the same downloads, joins it: `apply_superseding_writes` takes
            // the joined range out of the same downloads, as it would each part.
            match writes.last_mut() {
                Some(last) if last.2 == sequence && last.0.wrapping_add(last.1) == device_addr => {
                    last.1 += size;
                }
                _ => writes.push((device_addr, size, sequence)),
            }
        }
        DownloadLanding::r#await(device_addr, size);
    }

    /// Applies the writes `supersede_read_downloads` published: each one takes
    /// its bytes out of the `write_ranges` of the downloads recorded before it
    /// (`first` is the download the caller already took off the queue).
    /// Called inside a landing, under the cache's lock.
    fn apply_superseding_writes(&mut self, first: &mut ReadDownload<P::AsyncBuffer>) {
        let writes = std::mem::take(
            &mut *self
                .superseding_writes
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        for (device_addr, size, sequence) in writes {
            for download in std::iter::once(&mut *first).chain(self.read_downloads.iter_mut()) {
                if download.sequence < sequence {
                    download.write_ranges.subtract(device_addr, size as usize);
                }
            }
        }
    }

    /// `write_read_downloads` up to the newest read download over the range,
    /// if the host GPU ran it. Returns whether it did.
    ///
    /// Lichii `BufferCache<P>::WriteFinishedReadDownloads` (buffer_cache.h:871-889).
    fn write_finished_read_downloads(&mut self, device_addr: VAddr, size: u64) -> bool {
        if P::IS_OPENGL {
            return false;
        }
        let mut tick = None;
        for download in &self.read_downloads {
            if range_set_intersects(&download.write_ranges, device_addr, size) {
                tick = Some(download.tick);
            }
        }
        let Some(tick) = tick else {
            return false;
        };
        if !self.runtime.is_free_now(tick) {
            return false;
        }
        self.write_read_downloads(tick);
        true
    }

    /// After a draw (`dispatch` false) or a dispatch was recorded: a dispatch's
    /// pages get their early downloads at once (the scheduler is outside any
    /// render pass), and early downloads the host GPU ran go to guest memory,
    /// where their reads then find them. Asking the host GPU is a call: after
    /// each dispatch, and every few draws.
    ///
    /// Lichii `BufferCache<P>::NoteWorkRecorded` (buffer_cache.h:890-904).
    pub fn note_work_recorded(&mut self, dispatch: bool) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            return;
        }
        if dispatch {
            self.record_early_downloads();
        }
        if self.pending_early_downloads != 0 {
            let check = dispatch || {
                self.early_landing_checks = self.early_landing_checks.wrapping_add(1);
                self.early_landing_checks % 32 == 0
            };
            if check {
                let front_tick = self
                    .read_downloads
                    .front()
                    .map(|download| download.tick)
                    .expect("pending early downloads are read downloads");
                if self.runtime.is_free_now(front_tick) {
                    self.write_completed_read_downloads();
                }
            }
        }
    }

    /// A guest read of the pages `[begin, end)`: learns which pages the guest
    /// reads after the GPU writes them. `gpu_modified`: the read found GPU
    /// writes not yet in guest memory.
    ///
    /// Lichii `BufferCache<P>::NoteReadBack` (buffer_cache.h:906-938).
    fn note_read_back(&mut self, begin: VAddr, end: VAddr, gpu_modified: bool) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            return;
        }
        if !gpu_modified && self.read_back_pages.is_empty() {
            return;
        }
        let mut page = begin;
        while page < end {
            let mut index = self.read_back_pages.partition_point(|entry| entry.page < page);
            if index == self.read_back_pages.len() || self.read_back_pages[index].page != page {
                // Learned from reads that find GPU writes.
                if !gpu_modified {
                    page += DEVICE_PAGESIZE;
                    continue;
                }
                if self.read_back_pages.len() >= MAX_READ_BACK_PAGES {
                    // The page whose writes were read longest ago makes room.
                    let oldest = self
                        .read_back_pages
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, entry)| entry.last_read)
                        .map(|(index, _)| index)
                        .expect("read_back_pages is full");
                    self.read_back_pages.remove(oldest);
                    index = self.read_back_pages.partition_point(|entry| entry.page < page);
                }
                self.read_back_pages.insert(
                    index,
                    ReadBackPage { page, written: true, ..ReadBackPage::default() },
                );
                self.read_back_first
                    .store(self.read_back_pages[0].page, Ordering::Release);
                self.read_back_last.store(
                    self.read_back_pages[self.read_back_pages.len() - 1].page,
                    Ordering::Release,
                );
            }
            let entry = &mut self.read_back_pages[index];
            if entry.written {
                entry.written = false;
                entry.unread_writes = 0;
                entry.reads = (entry.reads + 1).min(EARLY_AFTER_READS);
                self.read_back_reads += 1;
                entry.last_read = self.read_back_reads;
            }
            // Otherwise nothing new since its last read.
            page += DEVICE_PAGESIZE;
        }
    }

    /// Any thread: whether `device_addr`'s page may be a read-back page, from
    /// the first and last of them, without the cache's lock.
    ///
    /// Lichii `BufferCache<P>::MayBeReadBackPage` (buffer_cache_base.h:331-337).
    pub fn may_be_read_back_page(&self, device_addr: VAddr) -> bool {
        let page = device_addr & !(DEVICE_PAGESIZE - 1);
        page >= self.read_back_first.load(Ordering::Acquire)
            && page <= self.read_back_last.load(Ordering::Acquire)
    }

    /// A query result over `[device_addr, device_addr + size)` that the query
    /// cache writes to guest memory later: kept while it lies on a page that
    /// gets early downloads, so a GPU write over it after the report stays
    /// GPU-modified when an early download lands it (`finish_report` ends it).
    /// Returns whether it was kept.
    ///
    /// Lichii `BufferCache<P>::NoteReportPending` (buffer_cache.h:940-950).
    pub fn note_report_pending(&mut self, device_addr: VAddr, size: u64) -> bool {
        if !P::IS_OPENGL && P::USE_MEMORY_MAPS {
            let page = device_addr & !(DEVICE_PAGESIZE - 1);
            if self
                .read_back_pages
                .binary_search_by_key(&page, |entry| entry.page)
                .is_ok()
            {
                self.pending_reports.push(PendingReport {
                    addr: device_addr,
                    size,
                    rewritten: false,
                });
                return true;
            }
        }
        false
    }

    /// The query cache wrote or dropped a result `note_report_pending` kept.
    ///
    /// Lichii `BufferCache<P>::FinishReport` (buffer_cache.h:952-961).
    pub fn finish_report(&mut self, device_addr: VAddr, size: u64) {
        if let Some(index) = self
            .pending_reports
            .iter()
            .position(|report| report.addr == device_addr && report.size == size)
        {
            self.pending_reports.remove(index);
        }
    }

    /// A GPU write over `[device_addr, device_addr + size)`: marks the kept
    /// query results it covers as rewritten, and learns the read-back pages it
    /// writes, queueing early downloads for those the guest reads after each
    /// write.
    ///
    /// Lichii `BufferCache<P>::NoteReadBackWrite` (buffer_cache.h:963-993).
    fn note_read_back_write(&mut self, device_addr: VAddr, size: u64) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            return;
        }
        for report in &mut self.pending_reports {
            if report.addr < device_addr + size && device_addr < report.addr + report.size {
                report.rewritten = true;
            }
        }
        if self.read_back_pages.is_empty() {
            return;
        }
        let end = device_addr + size;
        let mut index = self
            .read_back_pages
            .partition_point(|entry| entry.page < (device_addr & !(DEVICE_PAGESIZE - 1)));
        while index < self.read_back_pages.len() && self.read_back_pages[index].page < end {
            let entry = &mut self.read_back_pages[index];
            entry.written = true;
            if entry.unread_writes < MAX_UNREAD_WRITES {
                entry.unread_writes += 1;
            } else {
                // The guest no longer reads it after its writes.
                entry.reads = 0;
            }
            if entry.reads >= EARLY_AFTER_READS && !self.early_pages.contains(&entry.page) {
                self.early_pages.push(entry.page);
            }
            index += 1;
        }
    }

    /// Records the early downloads of the pages `note_read_back_write` queued,
    /// right behind the work that wrote them. Bounded: past
    /// MAX_PENDING_EARLY_DOWNLOADS or EARLY_BYTES_PER_FRAME, the reads of these
    /// pages flush on demand.
    ///
    /// Lichii `BufferCache<P>::RecordEarlyDownloads` (buffer_cache.h:994-1012).
    fn record_early_downloads(&mut self) {
        if P::IS_OPENGL || !P::USE_MEMORY_MAPS || !P::TAKES_READ_DOWNLOADS {
            return;
        }
        if self.early_pages.is_empty() {
            return;
        }
        let pages: SmallVec<[(VAddr, u64); 8]> = self
            .early_pages
            .iter()
            .map(|&page| (page, DEVICE_PAGESIZE))
            .collect();
        self.early_pages.clear();
        if self.pending_early_downloads >= MAX_PENDING_EARLY_DOWNLOADS
            || self.early_bytes_this_frame >= EARLY_BYTES_PER_FRAME
        {
            return;
        }
        self.record_read_download(&pages, true);
    }

    /// Downloads the GPU-modified bytes of several ranges with one wait for
    /// the host GPU.
    ///
    /// Lichii `BufferCache<P>::DownloadRangesMemory` (buffer_cache.h:462-570).
    /// ruzu's buffers have no persistent mapping (Lichii `Buffer::Mapped`), so
    /// every copy goes through the staging buffer.
    fn download_ranges_memory(&mut self, ranges: &[(VAddr, u64)]) {
        if !P::USE_MEMORY_MAPS {
            for &(device_addr, size) in ranges {
                self.download_memory(device_addr, size);
            }
            return;
        }
        let mut staged: SmallVec<[(BufferId, BufferCopy); 16]> = SmallVec::new();
        let mut total_size_bytes = 0u64;
        for &(range_addr, range_size) in ranges {
            let mut spans: SmallVec<[(BufferId, VAddr, VAddr, VAddr); 4]> = SmallVec::new();
            self.for_each_buffer_in_range(range_addr, range_size, |buffer_id, buffer| {
                let buffer_addr = buffer.cpu_addr();
                let begin = range_addr.max(buffer_addr);
                let end = (range_addr + range_size).min(buffer_addr + buffer.size_bytes() as u64);
                if begin < end {
                    spans.push((buffer_id, buffer_addr, begin, end));
                }
            });
            for (buffer_id, buffer_addr, begin, end) in spans {
                let mut runs: SmallVec<[(VAddr, u64); 4]> = SmallVec::new();
                self.memory_tracker.for_each_download_range_and_clear(
                    begin,
                    end - begin,
                    &mut |run_addr, run_size| runs.push((run_addr, run_size)),
                );
                for (run_addr, run_size) in runs {
                    let mut modified: SmallVec<[(VAddr, VAddr); 4]> = SmallVec::new();
                    self.gpu_modified_ranges.for_each_in_range(
                        run_addr,
                        run_size as usize,
                        |start, range_end| modified.push((start, range_end)),
                    );
                    for (start, range_end) in modified {
                        staged.push((
                            buffer_id,
                            BufferCopy {
                                src_offset: start - buffer_addr,
                                dst_offset: total_size_bytes,
                                size: range_end - start,
                            },
                        ));
                        constexpr_align_up(&mut total_size_bytes, range_end - start, 64);
                    }
                    self.clear_replaced_download(run_addr, run_size);
                    self.gpu_modified_ranges.subtract(run_addr, run_size as usize);
                }
            }
        }
        if staged.is_empty() {
            return;
        }
        let staging = self.runtime.download_staging_buffer(total_size_bytes, false);
        for (buffer_id, copy) in staged.iter_mut() {
            copy.dst_offset += staging.offset();
            self.slot_buffers[*buffer_id].mark_usage(copy.src_offset, copy.size);
            self.runtime.copy_buffer_to_staging(
                &staging,
                &self.slot_buffers[*buffer_id],
                std::slice::from_ref(copy),
                true,
            );
        }
        self.runtime.finish();
        // Once the host GPU ran the copies: the CPU writes collected meanwhile
        // keep their bytes too.
        let mut landing_begin = !0u64;
        let mut landing_end = 0u64;
        for (buffer_id, copy) in &staged {
            let address = self.slot_buffers[*buffer_id].cpu_addr() + copy.src_offset;
            landing_begin = landing_begin.min(address);
            landing_end = landing_end.max(address + copy.size);
        }
        let landing = DownloadLanding::new(landing_begin, landing_end);
        let cpu_written = self.pending_cpu_write_ranges();
        let mapped = staging.mapped_span();
        for (buffer_id, copy) in &staged {
            let address = self.slot_buffers[*buffer_id].cpu_addr() + copy.src_offset;
            let offset = (copy.dst_offset - staging.offset()) as usize;
            self.write_downloaded_memory(
                &cpu_written,
                address,
                &mapped[offset..offset + copy.size as usize],
            );
        }
        drop(landing);
    }

    /// Writes the read downloads up to `tick` to guest memory, oldest first
    /// (`mutex` held, the host GPU past `tick`).
    ///
    /// Lichii `BufferCache<P>::WriteReadDownloads` (buffer_cache.h:1137-1219;
    /// its read check, early-download and pending-report parts are not
    /// ported).
    fn write_read_downloads(&mut self, tick: u64) {
        if P::IS_OPENGL {
            return;
        }
        while self.read_downloads.front().is_some_and(|download| download.tick <= tick) {
            let mut download = self
                .read_downloads
                .pop_front()
                .expect("the loop condition saw a front read download");
            // Guest memory this writes. The guest CPU writes collected from now
            // on store their bytes once this download is in guest memory.
            let mut landing_begin = !0u64;
            let mut landing_end = 0u64;
            for copy in &download.copies {
                landing_begin = landing_begin.min(copy.src_offset);
                landing_end = landing_end.max(copy.src_offset + copy.size);
            }
            let landing = DownloadLanding::new(landing_begin, landing_end);
            // GPU-side writes published since the last landing (ruzu-specific,
            // see supersede_read_downloads).
            self.apply_superseding_writes(&mut download);
            // CPU writes are collected before they reach guest memory, and stay
            // pending until applied, which takes them out of write_ranges
            // (clear_replaced_download): either way they keep their bytes.
            let cpu_written = self.pending_cpu_write_ranges();
            let base = download.staging.mapped_span();
            let staging_offset = download.staging.offset();
            for copy in &download.copies {
                let copy_addr = copy.src_offset;
                let data_start = (copy.dst_offset - staging_offset) as usize;
                let data = &base[data_start..data_start + copy.size as usize];
                let mut parts: SmallVec<[(VAddr, VAddr); 4]> = SmallVec::new();
                download.write_ranges.for_each_in_range(
                    copy_addr,
                    copy.size as usize,
                    |start, end| parts.push((start, end)),
                );
                for (start, end) in parts {
                    self.write_downloaded_memory(
                        &cpu_written,
                        start,
                        &data[(start - copy_addr) as usize..(end - copy_addr) as usize],
                    );
                }
            }
            // A query result older than these bytes lands over them later: they
            // stay GPU-modified, for a later read to download again.
            for report in &self.pending_reports {
                if report.rewritten {
                    download.clean_ranges.subtract(report.addr, report.size as usize);
                    self.read_download_ranges.subtract(report.addr, report.size as usize);
                }
            }
            download.clean_ranges.for_each(|start, end| {
                self.gpu_modified_ranges.subtract(start, (end - start) as usize);
                self.read_download_ranges.subtract(start, (end - start) as usize);
            });
            // As a synchronous download leaves them: pages without GPU-modified
            // bytes left are clean in the tracker too.
            download.clean_ranges.for_each(|start, end| {
                let last = end.div_ceil(DEVICE_PAGESIZE) * DEVICE_PAGESIZE;
                let mut page = start & !(DEVICE_PAGESIZE - 1);
                while page < last {
                    if !self.is_region_gpu_modified(page, DEVICE_PAGESIZE as usize) {
                        self.memory_tracker.unmark_region_as_gpu_modified(page, DEVICE_PAGESIZE);
                    }
                    page += DEVICE_PAGESIZE;
                }
            });
            // Freed by the GPU thread (tick_frame).
            self.async_buffers_death_ring.push_back(download.staging);
            if download.early {
                self.pending_early_downloads -= 1;
            }
            G_READ_DOWNLOADS.fetch_sub(1, Ordering::Release);
            drop(landing);
        }
    }

    /// `write_read_downloads` for those the host GPU has completed: nothing
    /// waits.
    ///
    /// Lichii `BufferCache<P>::WriteCompletedReadDownloads` (buffer_cache.h:1221-1228).
    fn write_completed_read_downloads(&mut self) {
        if P::IS_OPENGL {
            return;
        }
        while let Some(tick) = self.read_downloads.front().map(|download| download.tick) {
            if !self.runtime.is_free(tick) {
                break;
            }
            self.write_read_downloads(tick);
        }
    }

    /// Whether every GPU-modified byte in the range is in a read download's
    /// clean_ranges.
    ///
    /// Lichii `BufferCache<P>::ReadDownloadsCover` (buffer_cache.h:1230-1242).
    fn read_downloads_cover(&self, device_addr: VAddr, size: u64) -> bool {
        let mut covered = true;
        self.gpu_modified_ranges.for_each_in_range(device_addr, size as usize, |start, end| {
            let mut next = start;
            self.read_download_ranges.for_each_in_range(start, (end - start) as usize, |lower, upper| {
                covered = covered && lower <= next;
                next = next.max(upper);
            });
            covered = covered && next >= end;
        });
        covered
    }

    /// CPU writes collected but not yet applied (`set_pending_cpu_writes`).
    ///
    /// Lichii `BufferCache<P>::PendingCpuWriteRanges` (buffer_cache.h:2175-2183).
    fn pending_cpu_write_ranges(&self) -> RangeSet {
        let mut ranges = RangeSet::new();
        if let Some(pending_cpu_writes) = &self.pending_cpu_writes {
            pending_cpu_writes(&mut |device_addr, size| ranges.add(device_addr, size));
        }
        ranges
    }

    /// Writes downloaded bytes to guest memory, except over `cpu_written`.
    /// Callers take `cpu_written` inside a `DownloadLanding` over the bytes
    /// and write in it.
    ///
    /// Lichii `BufferCache<P>::WriteDownloadedMemory` (buffer_cache.h:2185-2204;
    /// its EDEN_NX2_READ_CHECK bookkeeping is not ported).
    fn write_downloaded_memory(&self, cpu_written: &RangeSet, device_addr: VAddr, data: &[u8]) {
        let Some(device_memory) = self.device_memory.as_ref() else {
            return;
        };
        let size = data.len() as u64;
        if !range_set_intersects(cpu_written, device_addr, size) {
            device_memory.write_block_unsafe(device_addr, data);
            return;
        }
        let mut parts = RangeSet::new();
        parts.add(device_addr, data.len());
        cpu_written.for_each_in_range(device_addr, data.len(), |start, end| {
            parts.subtract(start, (end - start) as usize);
        });
        parts.for_each(|start, end| {
            device_memory.write_block_unsafe(
                start,
                &data[(start - device_addr) as usize..(end - device_addr) as usize],
            );
        });
    }
}

/// Lichii `BufferCache<P>::~BufferCache` (buffer_cache.h:72-76).
impl<P: BufferCacheParams, DT: DeviceTracker> Drop for BufferCache<P, DT> {
    fn drop(&mut self) {
        G_READ_DOWNLOADS.fetch_sub(self.read_downloads.len() as u32, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// RasterizerDownloadArea — return type for GetFlushArea
// ---------------------------------------------------------------------------

/// Describes an area that must be flushed from GPU to CPU.
#[derive(Debug, Clone, Copy)]
pub struct RasterizerDownloadArea {
    pub start_address: VAddr,
    pub end_address: VAddr,
    pub preemtive: bool,
    /// Lichii `RasterizerDownloadArea::in_flight` (see
    /// `crate::rasterizer_download_area`).
    pub in_flight: bool,
}

#[cfg(test)]
mod tests {
    use super::super::word_manager::DeviceTracker;
    use super::*;

    struct DummyTracker;
    impl DeviceTracker for DummyTracker {
        fn update_pages_cached_batch(&self, _ranges: &[(VAddr, usize)], _delta: i32) {}
    }

    struct TestParams<const MAPPED: bool = false>;
    impl<const MAPPED: bool> BufferCacheParams for TestParams<MAPPED> {
        type Runtime = TestBufferCacheRuntime;
        type Buffer = TestBuffer;
        type AsyncBuffer = StagingBufferRef;

        const IS_OPENGL: bool = false;
        const HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS: bool = false;
        const HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT: bool = true;
        const NEEDS_BIND_UNIFORM_INDEX: bool = false;
        const NEEDS_BIND_STORAGE_INDEX: bool = false;
        const USE_MEMORY_MAPS: bool = MAPPED;
        const SEPARATE_IMAGE_BUFFER_BINDINGS: bool = false;
        const USE_MEMORY_MAPS_FOR_UPLOADS: bool = MAPPED;
    }

    struct TestOpenGlParams;
    impl BufferCacheParams for TestOpenGlParams {
        type Runtime = TestBufferCacheRuntime;
        type Buffer = TestBuffer;
        type AsyncBuffer = StagingBufferRef;

        const IS_OPENGL: bool = true;
        const HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS: bool = false;
        const HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT: bool = true;
        const NEEDS_BIND_UNIFORM_INDEX: bool = false;
        const NEEDS_BIND_STORAGE_INDEX: bool = false;
        const USE_MEMORY_MAPS: bool = false;
        const SEPARATE_IMAGE_BUFFER_BINDINGS: bool = false;
        const USE_MEMORY_MAPS_FOR_UPLOADS: bool = false;
    }

    struct TestLimitedIndexParams;
    impl BufferCacheParams for TestLimitedIndexParams {
        type Runtime = TestBufferCacheRuntime;
        type Buffer = TestBuffer;
        type AsyncBuffer = StagingBufferRef;

        const IS_OPENGL: bool = false;
        const HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS: bool = false;
        const HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT: bool = false;
        const NEEDS_BIND_UNIFORM_INDEX: bool = false;
        const NEEDS_BIND_STORAGE_INDEX: bool = false;
        const USE_MEMORY_MAPS: bool = false;
        const SEPARATE_IMAGE_BUFFER_BINDINGS: bool = false;
        const USE_MEMORY_MAPS_FOR_UPLOADS: bool = false;
    }

    struct IdentityGpuMemory;

    struct NativeGpuMemory;
    impl GpuMemoryAccess for NativeGpuMemory {
        fn uses_native_tiling(&self) -> bool { true }
        fn gpu_to_cpu_address(&self, address: u64) -> Option<u64> { Some(address) }
        fn read_u64(&self, _: u64) -> Option<u64> { None }
        fn read_u32(&self, _: u64) -> Option<u32> { None }
        fn is_within_gpu_address_range(&self, _: u64) -> bool { true }
        fn max_continuous_range(&self, _: u64, size: u64) -> u64 { size }
        fn get_memory_layout_size(&self, _: u64) -> u64 { 0x20000 }
    }

    struct TrappedMemory {
        memory: SharedDeviceMemory,
        traps: Arc<std::sync::Mutex<Vec<(u64, usize)>>>,
    }

    #[test]
    fn gpu_memory_adapter_replacement_and_clear_hold_cache_lock() {
        struct LockCheckedMemory(Arc<common::spin_recursive_mutex::SpinRecursiveMutex>);
        impl Drop for LockCheckedMemory {
            fn drop(&mut self) {
                let mutex = Arc::clone(&self.0);
                // Reentrant acquisition on this thread would hide a missing lock.
                assert!(std::thread::spawn(move || mutex.try_lock().is_none())
                    .join().unwrap(), "adapter destruction must exclude CPU flush readers");
            }
        }
        impl GpuMemoryAccess for LockCheckedMemory {
            fn gpu_to_cpu_address(&self, _: u64) -> Option<u64> { None }
            fn read_u64(&self, _: u64) -> Option<u64> { None }
            fn read_u32(&self, _: u64) -> Option<u32> { None }
            fn is_within_gpu_address_range(&self, _: u64) -> bool { false }
            fn max_continuous_range(&self, _: u64, _: u64) -> u64 { 0 }
            fn get_memory_layout_size(&self, _: u64) -> u64 { 0 }
        }
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default());
        cache.set_gpu_memory(Box::new(LockCheckedMemory(Arc::clone(&cache.mutex))));
        cache.set_gpu_memory(Box::new(LockCheckedMemory(Arc::clone(&cache.mutex))));
        cache.clear_gpu_memory();
        assert!(cache.gpu_memory.is_none());
    }
    impl DeviceMemoryAccess for TrappedMemory {
        fn supports_read_traps(&self) -> bool { true }
        fn arm_read_traps(&self, address: u64, size: usize) {
            self.traps.lock().unwrap().push((address, size));
        }
        fn get_pointer(&self, address: u64) -> Option<*const u8> { self.memory.get_pointer(address) }
        fn read_block_unsafe(&self, address: u64, dst: &mut [u8]) { self.memory.read_block_unsafe(address, dst); }
        fn write_block_unsafe(&self, address: u64, src: &[u8]) { self.memory.write_block_unsafe(address, src); }
    }

    #[test]
    fn native_gpu_writes_download_on_read_and_rearm_after_consumption() {
        const CHILD: &str = "RUZU_TEST_DEMAND_DOWNLOAD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "buffer_cache::buffer_cache::tests::native_gpu_writes_download_on_read_and_rearm_after_consumption"])
                .env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
        let bytes = Arc::new(parking_lot::Mutex::new(vec![0; 0x20000]));
        let traps = Arc::new(std::sync::Mutex::new(Vec::new()));
        cache.set_gpu_memory(Box::new(NativeGpuMemory));
        cache.set_device_memory(Box::new(TrappedMemory {
            memory: SharedDeviceMemory { bytes: bytes.clone() }, traps: traps.clone(),
        }));
        let address = 0x10000;
        let id = cache.create_buffer(address, 0x3000, false);
        cache.memory_tracker.unmark_region_as_cpu_modified(address, 0x3000);
        let payload = [0x12, 0x34, 0x56, 0x78];
        let offset = cache.slot_buffers[id].offset(address);
        cache.slot_buffers[id].immediate_upload(offset as u64, &payload);
        cache.mark_written_buffer(id, address, 4, true);
        assert!(cache.uncommitted_gpu_modified_ranges.empty());
        assert_eq!(*traps.lock().unwrap(), [(address, 0x1000)]);
        cache.mark_written_buffer(id, address, 4, true);
        assert_eq!(traps.lock().unwrap().len(), 1);
        assert!(!cache.get_flush_area(address, 4).unwrap().preemtive);
        cache.download_memory(address, 4);
        assert_eq!(&bytes.lock()[address as usize..address as usize + 4], &payload);
        cache.mark_written_buffer(id, address, 4, true);
        assert_eq!(traps.lock().unwrap().len(), 2);
        // Only the preflushable middle page is queued, not the complete write.
        cache.memory_tracker.mark_region_as_preflushable(address + 0x1000, 0x1000);
        cache.mark_written_buffer(id, address, 0x3000, true);
        let mut queued = Vec::new();
        cache.uncommitted_gpu_modified_ranges.for_each(|start, end| queued.push((start, end)));
        assert_eq!(queued, [(address + 0x1000, address + 0x2000)]);
        assert!(!cache.get_flush_area(address + 0x800, 0x1800).unwrap().preemtive);
        cache.uncommitted_gpu_modified_ranges.clear();
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));
        cache.mark_written_buffer(id, address, 4, true);
        assert!(!cache.uncommitted_gpu_modified_ranges.empty(), "legacy channels keep fence downloads");
    }

    impl GpuMemoryAccess for IdentityGpuMemory {
        fn gpu_to_cpu_address(&self, gpu_addr: u64) -> Option<u64> {
            Some(gpu_addr)
        }

        fn read_u64(&self, _gpu_addr: u64) -> Option<u64> {
            None
        }

        fn read_u32(&self, _gpu_addr: u64) -> Option<u32> {
            None
        }

        fn is_within_gpu_address_range(&self, _gpu_addr: u64) -> bool {
            true
        }

        fn max_continuous_range(&self, _gpu_addr: u64, size: u64) -> u64 {
            size
        }

        fn get_memory_layout_size(&self, _gpu_addr: u64) -> u64 {
            0x1_0000
        }
    }

    struct SharedDeviceMemory {
        bytes: std::sync::Arc<parking_lot::Mutex<Vec<u8>>>,
    }

    impl DeviceMemoryAccess for SharedDeviceMemory {
        fn get_pointer(&self, _device_addr: u64) -> Option<*const u8> {
            None
        }

        fn read_block_unsafe(&self, device_addr: u64, dst: &mut [u8]) {
            let start = device_addr as usize;
            let end = start + dst.len();
            dst.copy_from_slice(&self.bytes.lock()[start..end]);
        }

        fn write_block_unsafe(&self, device_addr: u64, src: &[u8]) {
            let start = device_addr as usize;
            let end = start + src.len();
            self.bytes.lock()[start..end].copy_from_slice(src);
        }
    }

    struct ImmediateDeviceMemory {
        bytes: Vec<u8>,
        expose_pointer: bool,
    }

    impl DeviceMemoryAccess for ImmediateDeviceMemory {
        fn get_pointer(&self, device_addr: u64) -> Option<*const u8> {
            let offset = usize::try_from(device_addr).ok()?;
            if !self.expose_pointer || offset > self.bytes.len() {
                return None;
            }
            Some(self.bytes.as_ptr().wrapping_add(offset))
        }

        fn read_block_unsafe(&self, device_addr: u64, dst: &mut [u8]) {
            let start = device_addr as usize;
            dst.copy_from_slice(&self.bytes[start..start + dst.len()]);
        }

        fn write_block_unsafe(&self, _device_addr: u64, _src: &[u8]) {}
    }

    fn bind_test_channel(cache: &mut BufferCache<TestParams, DummyTracker>, bind_id: i32) {
        let channel = ChannelState::new(bind_id);
        cache.create_channel(&channel);
        cache.bind_to_channel(bind_id);
    }

    #[test]
    fn root_table_streams_the_current_prefix_only_for_an_unbound_native_bank() {
        use crate::engines::engine_interface::EngineInterface;
        let tracker = DummyTracker;
        let mut runtime = TestBufferCacheRuntime::default();
        runtime.mapped_uniform_writes = Some(Vec::new());
        let mut channel = ChannelState::new(7);
        channel.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, runtime);
        cache.create_channel(&channel);
        cache.bind_to_channel(channel.bind_id);
        let mut sizes = [[0; NUM_GRAPHICS_UNIFORM_BUFFERS as usize]; NUM_STAGES as usize];
        sizes[4][17] = 272;
        unsafe { cache.set_uniform_buffers_state(&[1 << 17; NUM_STAGES as usize], &sizes) };
        cache.bind_host_graphics_uniform_buffer(4, 17, 0, true);
        assert!(cache.runtime.mapped_uniform_writes.as_ref().unwrap().is_empty());
        let engine = cache.maxwell3d_mut().unwrap();
        engine.call_method(0x504 / 4, 0, true);
        engine.call_method(0x508 / 4, 0x44332211, true);
        cache.bind_host_graphics_uniform_buffer(4, 17, 0, true);
        let engine = cache.maxwell3d_mut().unwrap();
        engine.call_method(0x504 / 4, 0, true);
        engine.call_method(0x508 / 4, 0xffffffff, true);
        cache.bind_host_graphics_uniform_buffer(4, 17, 0, false);
        cache.bind_graphics_uniform_buffer(4, 17, 0, 16);
        cache.bind_host_graphics_uniform_buffer(4, 17, 0, true);
        let writes = cache.runtime.mapped_uniform_writes.as_ref().unwrap();
        assert_eq!(writes.len(), 2);
        assert_eq!(&writes[0][..4], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(&writes[1][..4], &[0xff; 4]);
        assert_eq!(&writes[0][4..], &[0; 268]);
    }

    #[test]
    fn explicit_zero_uniform_buffer_address_binds_null_without_translation() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 7);
        cache.bind_graphics_uniform_buffer(4, 6, 0, 0x100);
        let binding = cache.channel_caches.current_channel_state().unwrap().uniform_buffers[4][6];
        assert_eq!(binding.device_addr, 0);
        assert_eq!(binding.size, 0x100);
        assert_eq!(binding.buffer_id, NULL_BUFFER_ID);
        assert_eq!(cache.find_buffer(binding.device_addr, binding.size, false), NULL_BUFFER_ID);
    }

    #[test]
    #[should_panic(expected = "gpu_addr=0x1234")]
    fn nonzero_unmapped_uniform_buffer_address_is_not_silently_null() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 7);
        cache.bind_graphics_uniform_buffer(4, 6, 0x1234, 0x100);
    }

    #[test]
    fn native_device_ranges_above_16gib_fit_the_buffer_page_table() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        // Actual MKW crash page, then the final page of upstream's 36-bit
        // device address space. Unallocated pages must be skipped normally.
        for address in [271904u64 << CACHING_PAGEBITS, (1u64 << 36) - CACHING_PAGESIZE] {
            BufferCache::<TestParams, DummyTracker>::for_each_buffer_in_range_impl(
                &cache.page_table[..], &mut cache.slot_buffers,
                address, CACHING_PAGESIZE,
                |_, _| panic!("unallocated device page produced a buffer"),
            );
        }
    }

    #[test]
    fn test_buffer_cache_construction() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        assert!(!cache.has_uncommitted_flushes());
        assert!(!cache.should_wait_async_flushes());
        assert_eq!(cache.page_table.len(), PAGE_TABLE_SIZE);
        for _ in 0..4 {
            cache.upload_copies.push(BufferCopy::default());
        }
        assert!(!cache.upload_copies.spilled());
    }

    #[test]
    fn buffer_cache_exposes_upstream_single_vertex_binding_helper() {
        let helper: fn(
            &mut BufferCache<TestParams, DummyTracker>,
            u32,
            &mut TestBuffer,
            u32,
            u32,
            u32,
        ) = BufferCache::<TestParams, DummyTracker>::bind_host_vertex_buffer;
        let _ = helper;
    }

    #[test]
    fn construction_uses_upstream_reported_device_memory_thresholds() {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::with_device_local_memory(8 * 1024 * 1024 * 1024),
        );

        assert_eq!(cache.minimum_memory, 6_012_954_215);
        assert_eq!(cache.critical_memory, 7_730_941_133);
    }

    #[test]
    fn changing_uniform_buffer_masks_clears_fast_bindings_without_persistent_bindings() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 1);
        let sizes = [[0; NUM_GRAPHICS_UNIFORM_BUFFERS as usize]; NUM_STAGES as usize];
        let first_mask = [1; NUM_STAGES as usize];

        unsafe { cache.set_uniform_buffers_state(&first_mask, &sizes) };
        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .uniform_buffer_sizes
                .unwrap()
                .as_ptr()
                .cast_const(),
            std::ptr::from_ref(&sizes)
        );
        cache
            .current_channel_state_mut()
            .unwrap()
            .fast_bound_uniform_buffers
            .fill(0xFFFF_FFFF);

        unsafe { cache.set_uniform_buffers_state(&first_mask, &sizes) };
        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .fast_bound_uniform_buffers,
            [0xFFFF_FFFF; NUM_STAGES as usize]
        );

        let second_mask = [2; NUM_STAGES as usize];
        unsafe { cache.set_uniform_buffers_state(&second_mask, &sizes) };
        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .fast_bound_uniform_buffers,
            [0; NUM_STAGES as usize]
        );
    }

    #[test]
    fn compute_uniform_buffer_sizes_keep_the_upstream_pipeline_pointer() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 3);
        let sizes = [0x40; NUM_COMPUTE_UNIFORM_BUFFERS as usize];

        unsafe { cache.set_compute_uniform_buffer_state(1, &sizes) };

        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .compute_uniform_buffer_sizes
                .unwrap()
                .as_ptr()
                .cast_const(),
            std::ptr::from_ref(&sizes)
        );
    }

    #[test]
    fn channel_binding_rebinds_live_engines_and_preserves_per_channel_payload() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut channel_a = ChannelState::new(11);
        channel_a.maxwell_3d = Some(Box::new(crate::engines::maxwell_3d::Maxwell3D::new()));
        channel_a.kepler_compute = Some(Box::default());
        let mut channel_b = ChannelState::new(12);
        channel_b.maxwell_3d = Some(Box::new(crate::engines::maxwell_3d::Maxwell3D::new()));
        channel_b.kepler_compute = Some(Box::default());
        let maxwell_a = (&**channel_a.maxwell_3d.as_ref().unwrap() as *const _) as usize;
        let maxwell_b = (&**channel_b.maxwell_3d.as_ref().unwrap() as *const _) as usize;

        cache.create_channel(&channel_a);
        cache.create_channel(&channel_b);
        cache.bind_to_channel(channel_a.bind_id);
        assert_eq!(cache.channel_caches.maxwell3d, Some(maxwell_a));
        cache
            .current_channel_state_mut()
            .unwrap()
            .enabled_uniform_buffer_masks[0] = 0x55;

        cache.bind_to_channel(channel_b.bind_id);
        assert_eq!(cache.channel_caches.maxwell3d, Some(maxwell_b));
        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .enabled_uniform_buffer_masks[0],
            0
        );

        cache.bind_to_channel(channel_a.bind_id);
        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .enabled_uniform_buffer_masks[0],
            0x55
        );
    }

    #[test]
    fn graphics_dirty_state_is_read_from_live_channel_maxwell() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut owner = ChannelState::new(13);
        owner.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        owner
            .maxwell_3d
            .as_mut()
            .unwrap()
            .dirty_flags_mut()
            .fill(false);

        cache.create_channel(&owner);
        cache.bind_to_channel(owner.bind_id);
        assert!(!cache.is_geometry_dirty(DirtyFlag::IndexBuffer));

        owner.maxwell_3d.as_mut().unwrap().dirty_flags_mut()
            [crate::dirty_flags::flags::INDEX_BUFFER as usize] = true;
        assert!(cache.is_geometry_dirty(DirtyFlag::IndexBuffer));

        cache.clear_geometry_dirty(DirtyFlag::IndexBuffer);
        assert!(
            !owner.maxwell_3d.as_ref().unwrap().dirty_flags()
                [crate::dirty_flags::flags::INDEX_BUFFER as usize]
        );
    }

    #[test]
    fn test_buffer_cache_mutex_is_reentrant() {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let _lock_a = cache.mutex.lock();
        let _lock_b = cache.mutex.lock();
    }

    #[test]
    fn test_buffer_cache_mutex_can_be_held_during_mutation() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mutex = Arc::clone(&cache.mutex);
        let _lock = mutex.lock();

        cache.set_draw_indirect(None);
    }

    #[test]
    fn test_for_each_enabled_bit() {
        let mut bits = Vec::new();
        BufferCache::<TestParams, DummyTracker>::for_each_enabled_bit(0b1010_0101u32, |idx| {
            bits.push(idx);
        });
        assert_eq!(bits, vec![0, 2, 5, 7]);
    }

    /// Lichii's storage binding cache: a hit needs the same pointer, size word, page table
    /// serial, alignment and kind; the set keeps the four most recent bindings.
    #[test]
    fn storage_binding_cache_hits_only_identical_keys() {
        let key = StorageBindingKey {
            owner: 1, gpu_addr: 0x1_0000, next_qword: 0, serial: 7, alignment: 4, flags: 2,
        };
        let binding = Binding { device_addr: 0x8000, gpu_addr: 0x1_0000, size: 0x100, ..NULL_BINDING };
        storage_binding_cache_store(key, binding);
        assert_eq!(storage_binding_cache_lookup(&key).map(|b| (b.device_addr, b.size)),
            Some((0x8000, 0x100)));
        assert!(storage_binding_cache_lookup(&StorageBindingKey { serial: 8, ..key }).is_none());
        assert!(storage_binding_cache_lookup(&StorageBindingKey { flags: 3, ..key }).is_none());
        // Four newer entries in the same set push it out.
        let set = storage_binding_cache_set(&key);
        let mut stored = 0;
        let mut serial = 100;
        while stored < STORAGE_BINDING_CACHE_WAYS {
            let other = StorageBindingKey { serial, ..key };
            serial += 1;
            if storage_binding_cache_set(&other) == set {
                storage_binding_cache_store(other, binding);
                stored += 1;
            }
        }
        assert!(storage_binding_cache_lookup(&key).is_none());
    }

    /// Lichii binds one storage slot per shader descriptor (`MAX_SSBOS`); with Eden's 16 slots
    /// and u32 masks, slots 16+ were dropped and every later descriptor shifted.
    #[test]
    fn storage_slots_cover_every_shader_descriptor() {
        assert_eq!(
            NUM_STORAGE_BUFFERS as usize,
            shader_recompiler::shader_info::Info::MAX_SSBOS
        );
        let mut bits = Vec::new();
        BufferCache::<TestParams, DummyTracker>::for_each_enabled_bit(1u64 << 63 | 1 << 17, |idx| {
            bits.push(idx);
        });
        assert_eq!(bits, vec![17, 63]);
    }

    #[test]
    fn immediate_buffer_uses_contiguous_guest_memory_across_page_boundary() {
        let memory = ImmediateDeviceMemory {
            bytes: (0..0x1020).map(|value| value as u8).collect(),
            expose_pointer: true,
        };
        let mut allocation = Vec::new();
        let span = BufferCache::<TestParams, DummyTracker>::immediate_buffer_with_data(
            &memory,
            &mut allocation,
            0xff0,
            0x20,
        );
        assert_eq!(span, &memory.bytes[0xff0..0x1010]);
        assert!(allocation.is_empty());
    }

    #[test]
    fn immediate_buffer_reads_non_contiguous_guest_memory_into_scratch() {
        let memory = ImmediateDeviceMemory {
            bytes: (0..64).map(|value| value as u8).collect(),
            expose_pointer: false,
        };
        let mut allocation = Vec::new();
        let span = BufferCache::<TestParams, DummyTracker>::immediate_buffer_with_data(
            &memory,
            &mut allocation,
            7,
            13,
        );
        assert_eq!(span, &memory.bytes[7..20]);
        assert_eq!(allocation.len(), 13);
    }

    #[test]
    fn immediate_buffer_shrinks_its_logical_span_like_scratch_buffer() {
        let mut allocation = Vec::new();
        BufferCache::<TestParams, DummyTracker>::immediate_buffer(&mut allocation, 64);
        let retained_capacity = allocation.capacity();
        let span = BufferCache::<TestParams, DummyTracker>::immediate_buffer(&mut allocation, 7);

        assert_eq!(span.len(), 7);
        assert_eq!(allocation.len(), 7);
        assert!(allocation.capacity() >= retained_capacity);
    }

    #[test]
    fn granular_upload_without_direct_pointer_keeps_upstream_empty_upload() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let device_addr = 0x1_0080;
        let mut bytes = vec![0; 0x2_0000];
        bytes[device_addr as usize..device_addr as usize + 4].copy_from_slice(&[1, 2, 3, 4]);
        cache.set_device_memory(Box::new(ImmediateDeviceMemory {
            bytes,
            expose_pointer: false,
        }));
        let buffer_id = cache.create_buffer(device_addr, 4, false);
        let copy = BufferCopy {
            src_offset: 0,
            dst_offset: u64::from(cache.slot_buffers[buffer_id].offset(device_addr)),
            size: 4,
        };

        cache.immediate_upload_memory(buffer_id, 4, &[copy]);

        let mut observed = [0xff; 4];
        cache.slot_buffers[buffer_id].immediate_download(copy.dst_offset, &mut observed);
        assert_eq!(observed, [0; 4]);
    }

    #[test]
    fn direct_upload_does_not_read_gpu_bytes_back_to_guest_memory() {
        check_upload_without_readback::<false>();
        check_upload_without_readback::<true>();
    }

    fn check_upload_without_readback<const MAPPED: bool>() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams<MAPPED>, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        let guest_bytes = Arc::new(parking_lot::Mutex::new(vec![0x11; 0x2_0000]));
        cache.set_device_memory(Box::new(SharedDeviceMemory { bytes: Arc::clone(&guest_bytes) }));
        let address = 0x1_0ff0;
        let id = cache.create_buffer(address, 32, false);
        let offset = u64::from(cache.slot_buffers[id].offset(address));
        cache.slot_buffers[id].immediate_upload(offset, &[0x77; 32]);
        cache.memory_tracker.unmark_region_as_cpu_modified(address, 32);
        cache.memory_tracker.mark_region_as_gpu_modified(address, 32);
        cache.gpu_modified_ranges.add(address, 32);
        // SynchronizeBuffer filters GPU-owned ranges before this low-level copy.
        // UploadMemory itself must neither download GPU data nor mutate guest RAM.
        let mut copies = [BufferCopy { src_offset: 0, dst_offset: offset, size: 32 }];
        if MAPPED {
            cache.mapped_upload_memory(id, 32, &mut copies);
        } else {
            cache.immediate_upload_memory(id, 32, &copies);
        }
        let mut uploaded = [0; 32];
        cache.slot_buffers[id].immediate_download(offset, &mut uploaded);
        assert_eq!(uploaded, [0x11; 32]);
        assert_eq!(&guest_bytes.lock()[address as usize..address as usize + 32], &[0x11; 32]);
    }

    #[test]
    fn test_is_range_granular() {
        // Same page
        assert!(BufferCache::<TestParams, DummyTracker>::is_range_granular(
            0x1000, 0x100
        ));
        // Cross page
        assert!(!BufferCache::<TestParams, DummyTracker>::is_range_granular(
            0x1F00, 0x200
        ));
        assert!(!BufferCache::<TestParams, DummyTracker>::is_range_granular(
            u64::MAX - 0x7ff,
            0x1000,
        ));
    }

    #[test]
    fn test_tick_frame_no_channel() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        // Should return early without panicking when channel_state is None.
        cache.tick_frame();
        assert_eq!(cache.frame_tick, 0);
    }

    #[test]
    fn tick_frame_preserves_upstream_unsigned_cache_ratio_overflow() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 2);
        let channel = cache.current_channel_state_mut().unwrap();
        channel.uniform_cache_hits[0] = 1 << 24;
        channel.uniform_cache_shots[0] = 1;

        cache.tick_frame();

        assert_eq!(
            cache
                .current_channel_state()
                .unwrap()
                .uniform_buffer_skip_cache_size,
            DEFAULT_SKIP_CACHE_SIZE
        );
    }

    #[test]
    fn tick_frame_shifts_cache_history_with_effective_upstream_memmove_order() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 3);
        let channel = cache.current_channel_state_mut().unwrap();
        channel.uniform_cache_hits[..3].copy_from_slice(&[11, 22, 33]);
        channel.uniform_cache_shots[..3].copy_from_slice(&[44, 55, 66]);

        cache.tick_frame();

        let channel = cache.current_channel_state().unwrap();
        assert_eq!(&channel.uniform_cache_hits[..4], &[0, 11, 22, 33]);
        assert_eq!(&channel.uniform_cache_shots[..4], &[0, 44, 55, 66]);
    }

    #[test]
    fn streamed_uniform_marker_forces_cached_rebind_on_vulkan() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 4);
        cache
            .current_channel_state_mut()
            .unwrap()
            .fast_bound_uniform_buffers[2] = 1 << 5;

        assert!(cache.has_fast_uniform_buffer_bound(2, 5));
    }

    #[test]
    fn limited_index_binding_tracks_the_bound_range() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestLimitedIndexParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut owner = ChannelState::new(5);
        owner.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        cache.create_channel(&owner);
        cache.bind_to_channel(owner.bind_id);
        let address = 0x2_0000;
        let size = 0x180;
        let buffer_id = cache.create_buffer(address, size, false);
        cache.current_channel_state_mut().unwrap().index_buffer = Binding {
            device_addr: address,
            size,
            buffer_id,
            ..NULL_BINDING
        };
        cache.slot_buffers[buffer_id].reset_usage_tracking();

        cache.bind_host_index_buffer();

        assert!(cache.slot_buffers[buffer_id].is_region_used(0, size as u64));
    }

    #[test]
    fn opengl_vertex_binding_tracks_the_bound_range() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestOpenGlParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut owner = ChannelState::new(6);
        owner.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        cache.create_channel(&owner);
        cache.bind_to_channel(owner.bind_id);
        let address = 0x3_0000;
        let size = 0x200;
        let buffer_id = cache.create_buffer(address, size, false);
        let binding = Binding {
            device_addr: address,
            size,
            buffer_id,
            ..NULL_BINDING
        };
        cache.update_vertex_buffer_slot(0, binding);
        cache.set_geometry_dirty(DirtyFlag::VertexBuffer(0));
        cache.slot_buffers[buffer_id].reset_usage_tracking();

        cache.bind_host_vertex_buffers();

        assert!(cache.slot_buffers[buffer_id].is_region_used(0, size as u64));
    }

    #[test]
    fn test_write_memory_marks_cpu_modified() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        // write_memory should not panic.
        cache.write_memory(0x10000, 0x1000);
    }

    #[test]
    fn dma_copy_cancels_pending_destination_download() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));
        let src = 0x1_0000;
        let dst = 0x2_0000;
        cache.create_buffer(src, 0x1000, false);
        cache.create_buffer(dst, 0x1000, false);
        cache.async_downloads.add(dst, 0x200);
        cache.uncommitted_gpu_modified_ranges.add(dst, 0x200);
        let mut committed = RangeSet::new();
        committed.add(dst, 0x200);
        cache.committed_gpu_modified_ranges.push_back(committed);

        assert!(cache.dma_copy(src, dst, 0x200));

        assert!(cache.async_downloads.empty());
        assert!(cache.uncommitted_gpu_modified_ranges.empty());
        assert!(cache.committed_gpu_modified_ranges[0].empty());
    }

    #[test]
    fn constant_data_reaches_buffers_only_where_the_cache_could_change_something() {
        // Addresses no other test uses: the GPU-written page bitmap is
        // process-wide (Lichii's is a global too).
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));
        // A buffer that was created but never synchronized: its pages are
        // CPU-modified as created, write_memory would change nothing.
        let id = cache.create_buffer(0xB_4001_0000, 0x1000, false);
        assert!(!cache.constant_data_reaches_buffers(0xB_4001_0000, 0x100));
        // A GPU write reaches them.
        cache.mark_written_buffer(id, 0xB_4001_0800, 4, false);
        assert!(cache.constant_data_reaches_buffers(0xB_4001_0800, 4));
        // So does an upload (synchronize_buffer clears the CPU marks).
        cache.memory_tracker.for_each_upload_range(0xB_4003_0000, 0x10, &mut |_, _| {});
        assert!(cache.constant_data_reaches_buffers(0xB_4003_0000, 4));
        // A DMA copy's GPU-modified destination, which the tracker never saw.
        let src = 0xB_4004_0000;
        let dst = 0xB_4005_0000;
        let src_id = cache.create_buffer(src, 0x1000, false);
        cache.create_buffer(dst, 0x1000, false);
        cache.mark_written_buffer(src_id, src, 0x20, false);
        assert!(!cache.constant_data_reaches_buffers(dst, 0x20));
        assert!(cache.dma_copy(src, dst, 0x20));
        assert!(cache.is_region_gpu_modified(dst, 0x20));
        assert!(cache.constant_data_reaches_buffers(dst, 0x20));
        // Elsewhere, nothing.
        assert!(!cache.constant_data_reaches_buffers(0xB_4007_0000, 0x1000));
    }

    #[test]
    fn constant_buffer_data_is_always_uploaded_again() {
        // Addresses no other test uses: the GPU-written page bitmap is
        // process-wide (Lichii's is a global too).
        // Whatever constant_data_reaches_buffers answers, the written range is
        // CPU-modified afterwards, so the next synchronize_buffer uploads it.
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));
        let address = 0xB_4011_0000;
        cache.create_buffer(address, 0x2000, false);
        // Never synchronized: skipped, and still CPU-modified as created.
        assert!(!cache.constant_data_reaches_buffers(address + 0x10, 4));
        assert!(cache.memory_tracker.is_region_cpu_modified(address + 0x10, 4));
        // Synchronized: the write reaches the cache, which marks it again
        // (keeping the page tracked, as no guest CPU access saw it).
        cache.memory_tracker.for_each_upload_range(address, 0x2000, &mut |_, _| {});
        assert!(!cache.memory_tracker.is_region_cpu_modified(address, 0x2000));
        assert!(cache.constant_data_reaches_buffers(address + 0x10, 4));
        cache.claim_cpu_writes(&[(address + 0x10, 4)]);
        cache.write_memory_with(address + 0x10, 4, true, true);
        assert!(cache.memory_tracker.is_region_cpu_modified(address + 0x10, 4));
        let mut uploads = Vec::new();
        cache
            .memory_tracker
            .for_each_upload_range(address, 0x2000, &mut |addr, size| uploads.push((addr, size)));
        assert_eq!(uploads, [(address, 0x1000)]);
        // On a page holding GPU-written data the write takes write_memory's
        // path: the written bytes leave the GPU-modified ranges.
        let id = cache.find_buffer(address, 0x2000, false);
        cache.mark_written_buffer(id, address + 0x1000, 0x100, false);
        cache.write_memory_with(address + 0x1080, 4, true, true);
        assert!(cache.memory_tracker.is_region_cpu_modified(address + 0x1080, 4));
        assert!(!cache.is_region_gpu_modified(address + 0x1080, 4));
        assert!(cache.is_region_gpu_modified(address + 0x1000, 4));
    }

    #[test]
    fn fence_policy_targets_compute_writes_and_gpu_owned_dma_copies() {
        use common::settings_enums::GpuFenceBehavior;
        struct RestoreFence(GpuFenceBehavior, bool);
        impl Drop for RestoreFence {
            fn drop(&mut self) {
                let mut values = common::settings::values_mut();
                values.gpu_fence_behavior.setting.set_value(self.0);
                values.gpu_fence_behavior.set_global(self.1);
            }
        }
        let _restore = {
            let values = common::settings::values();
            RestoreFence(*values.gpu_fence_behavior.get_value_global(), values.gpu_fence_behavior.using_global())
        };
        for policy in [GpuFenceBehavior::Default, GpuFenceBehavior::Immediate,
                       GpuFenceBehavior::Balanced, GpuFenceBehavior::Accurate] {
            {
                let mut values = common::settings::values_mut();
                values.gpu_fence_behavior.set_global(true);
                values.gpu_fence_behavior.set_value(policy);
            }
            let tracker = DummyTracker;
            let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
            let address = 0x10000;
            let id = cache.create_buffer(address, 0x1000, false);
            cache.runtime.current_tick = 9;
            cache.runtime.completed_tick = 8;
            cache.mark_written_buffer(id, address, 4, false);
            assert_eq!(cache.slot_buffers[id].write_tick(), 0);
            assert!(cache.is_region_gpu_modified(address, 4));
            cache.mark_written_buffer(id, address + 4, 4, true);
            assert_eq!(cache.slot_buffers[id].write_tick(), 9);
            assert_eq!(cache.find_buffer(address, 8, false), id);
            assert_eq!(cache.runtime.waited_ticks, if policy == GpuFenceBehavior::Accurate { vec![9] } else { vec![] });
            // A gap of just one tick must wait too; repeated completed use must not.
            assert_eq!(cache.find_buffer(address, 8, false), id);
            assert_eq!(cache.runtime.waited_ticks.len(), usize::from(policy == GpuFenceBehavior::Accurate));

            // Out-of-bounds growth must not take the existing-buffer wait path.
            let mut growing = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
            let id = growing.create_buffer(address, 0x1000, false);
            growing.runtime.current_tick = 9;
            growing.mark_written_buffer(id, address, 4, true);
            let enlarged_size = growing.slot_buffers[id].size_bytes() as u32 + 1;
            growing.find_buffer(address, enlarged_size, false);
            assert!(growing.runtime.queried_ticks.is_empty());

            for gpu_owned in [false, true] {
                let mut dma = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
                dma.set_gpu_memory(Box::new(IdentityGpuMemory));
                dma.create_buffer(address, 0x1000, false);
                dma.create_buffer(0x20000, 0x1000, false);
                if gpu_owned { dma.gpu_modified_ranges.add(address, 4); }
                let before = dma.runtime.finish_count;
                assert!(dma.dma_copy(address, 0x20000, 4));
                let expected = gpu_owned && matches!(policy, GpuFenceBehavior::Balanced | GpuFenceBehavior::Accurate);
                assert_eq!(dma.runtime.finish_count - before, usize::from(expected));
            }
        }
    }

    #[test]
    fn compute_storage_binding_requests_a_write_tick() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
        bind_test_channel(&mut cache, 17);
        let address = 0x10000;
        let id = cache.create_buffer(address, 0x1000, false);
        cache.runtime.current_tick = 23;
        let cs = cache.channel_caches.current_channel_state_mut().unwrap();
        cs.enabled_compute_storage_buffers = 1;
        cs.written_compute_storage_buffers = 1;
        cs.compute_storage_buffers[0] = Binding { buffer_id: id, device_addr: address, size: 4, ..NULL_BINDING };
        cache.bind_host_compute_storage_buffers();
        assert_eq!(cache.slot_buffers[id].write_tick(), 23);
        assert!(cache.is_region_gpu_modified(address, 4));
    }

    #[test]
    fn compute_storage_write_extent_limits_dirty_range_not_binding_size() {
        for (native, mark) in [(true, 0), (true, 0x1000), (false, 0x1000)] {
            let tracker = DummyTracker;
            let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
            bind_test_channel(&mut cache, 18);
            let address = 0x10000;
            let id = cache.create_buffer(address, 0x4000, false);
            let cs = cache.channel_caches.current_channel_state_mut().unwrap();
            cs.enabled_compute_storage_buffers = 1;
            cs.written_compute_storage_buffers = 1;
            cs.native_compute_storage_buffers = u64::from(native);
            cs.compute_storage_write_marks[0] = mark;
            cs.compute_storage_buffers[0] = Binding { buffer_id: id, device_addr: address, size: 0x4000, ..NULL_BINDING };
            cache.bind_host_compute_storage_buffers();
            assert_eq!(cache.is_region_gpu_modified(address, 1), !native || mark != 0);
            assert_eq!(cache.is_region_gpu_modified(address + 0x2000, 1), !native);
            assert_eq!(cache.current_channel_state().unwrap().compute_storage_buffers[0].size, 0x4000);
        }
    }

    #[test]
    fn dma_copy_mirrors_source_into_device_memory_destination() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));

        let src = 0x1_0000;
        let dst = 0x2_0000;
        let amount = 0x80;
        let bytes = std::sync::Arc::new(parking_lot::Mutex::new(vec![0u8; 0x3_0000]));
        {
            let mut memory = bytes.lock();
            for (index, byte) in memory[src..src + amount].iter_mut().enumerate() {
                *byte = index as u8 ^ 0x5a;
            }
            memory[dst..dst + amount].fill(0xcc);
        }
        cache.set_device_memory(Box::new(SharedDeviceMemory {
            bytes: std::sync::Arc::clone(&bytes),
        }));
        let src_buffer = cache.create_buffer(src as u64, 0x1000, false);
        let dst_buffer = cache.create_buffer(dst as u64, 0x1000, false);

        assert!(cache.dma_copy(src as u64, dst as u64, amount as u64));
        assert!(cache.slot_buffers[src_buffer].is_region_used(0, amount as u64));
        assert!(cache.slot_buffers[dst_buffer].is_region_used(0, amount as u64));

        let memory = bytes.lock();
        assert_eq!(&memory[dst..dst + amount], &memory[src..src + amount]);
    }

    #[test]
    fn dma_clear_marks_destination_usage() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        cache.set_gpu_memory(Box::new(IdentityGpuMemory));
        let dst = 0x2_0000;
        let buffer = cache.create_buffer(dst, 0x1000, false);

        assert!(cache.dma_clear(dst, 0x20, 0x3f80_0000));
        assert!(cache.slot_buffers[buffer].is_region_used(0, 0x80));
    }

    #[test]
    fn graphics_storage_binding_marks_the_bound_range_used() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 20);
        let address = 0x2_0000;
        let size = 0x180;
        let buffer_id = cache.create_buffer(address, 0x1000, false);
        cache.slot_buffers[buffer_id].reset_usage_tracking();
        let channel = cache.current_channel_state_mut().unwrap();
        channel.enabled_storage_buffers[0] = 1;
        channel.storage_buffers[0][0] = Binding {
            device_addr: address,
            size,
            buffer_id,
            ..NULL_BINDING
        };

        cache.bind_host_graphics_storage_buffers(0);

        assert!(cache.slot_buffers[buffer_id].is_region_used(0, size as u64));
    }

    /// GPU address space whose pages `0x1_0000` and `0x1_1000` map to
    /// non-contiguous device pages (`0x2_0000`, `0x5_0000`).
    struct SplitGpuMemory;

    impl GpuMemoryAccess for SplitGpuMemory {
        fn gpu_to_cpu_address(&self, gpu_addr: u64) -> Option<u64> {
            match gpu_addr & !0xFFF {
                0x1_0000 => Some(0x2_0000 + (gpu_addr & 0xFFF)),
                0x1_1000 => Some(0x5_0000 + (gpu_addr & 0xFFF)),
                _ => None,
            }
        }
        fn read_u64(&self, _gpu_addr: u64) -> Option<u64> {
            None
        }
        fn read_u32(&self, _gpu_addr: u64) -> Option<u32> {
            None
        }
        fn is_within_gpu_address_range(&self, _gpu_addr: u64) -> bool {
            true
        }
        fn max_continuous_range(&self, _gpu_addr: u64, size: u64) -> u64 {
            size
        }
        fn get_memory_layout_size(&self, _gpu_addr: u64) -> u64 {
            0x2000
        }
        fn get_id(&self) -> usize {
            3
        }
        fn get_submapped_range(&self, gpu_addr: u64, size: u64) -> Vec<(u64, u64)> {
            assert_eq!((gpu_addr, size), (0x1_0000, 0x2000));
            vec![(0x1_0000, 0x1000), (0x1_1000, 0x1000)]
        }
    }

    fn split_storage_cache(runtime: TestBufferCacheRuntime) -> BufferCache<TestParams, DummyTracker> {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, runtime);
        bind_test_channel(&mut cache, 22);
        cache.set_gpu_memory(Box::new(SplitGpuMemory));
        let channel = cache.current_channel_state_mut().unwrap();
        channel.enabled_storage_buffers[0] = 1;
        channel.storage_buffers[0][0] = Binding {
            device_addr: 0x2_0000,
            gpu_addr: 0x1_0000,
            size: 0x2000,
            buffer_id: NULL_BUFFER_ID,
            ..NULL_BINDING
        };
        cache
    }

    /// Eden a538cd9aff: a storage buffer split across two host mappings is
    /// resolved into two segments and bound through the multi-range path
    /// instead of the single-buffer descriptor.
    #[test]
    fn split_storage_buffer_binds_through_multi_range_segments() {
        let mut cache = split_storage_cache(TestBufferCacheRuntime::with_multi_range(false));

        cache.update_storage_buffers(0);
        let binding = cache.current_channel_state().unwrap().storage_buffers[0][0];
        assert!(binding.buffer_id.is_valid());
        assert_eq!(binding.segment_first, 0);
        assert_eq!(binding.segment_count, 2);
        assert_eq!(cache.graphics_segments.len(), 2);
        assert_eq!(cache.graphics_segments[0].device_addr, 0x2_0000);
        assert_eq!(cache.graphics_segments[0].size, 0x1000);
        assert_eq!(cache.graphics_segments[1].device_addr, 0x5_0000);
        assert_eq!(cache.graphics_segments[1].size, 0x1000);
        assert_ne!(
            cache.graphics_segments[0].buffer_id,
            cache.graphics_segments[1].buffer_id
        );

        cache.bind_host_graphics_storage_buffers(0);
        let key = (3u64 << 48) ^ 0x1_0000;
        assert_eq!(cache.runtime.multi_range_binds, vec![(key, false)]);
        assert_eq!(cache.runtime.multi_range_sources.len(), 2);
        assert_eq!(cache.runtime.multi_range_sources[0].1, 0);
        assert_eq!(cache.runtime.multi_range_sources[0].2, 0x1000);
        assert_eq!(cache.runtime.multi_range_sources[1].2, 0x1000);
        assert!(cache.runtime.storage_binds.is_empty());
        for segment in cache.graphics_segments.clone() {
            let offset = cache.slot_buffers[segment.buffer_id].offset(segment.device_addr);
            assert!(cache.slot_buffers[segment.buffer_id].is_region_used(offset as u64, 0x1000));
        }

        // The next graphics update starts from an empty pool.
        cache.do_update_graphics_buffers(false);
        let binding = cache.current_channel_state().unwrap().storage_buffers[0][0];
        assert_eq!(binding.segment_first, 0);
        assert_eq!(binding.segment_count, 2);
        assert_eq!(cache.graphics_segments.len(), 2);
    }

    #[test]
    fn split_storage_buffer_falls_back_without_multi_range_runtime() {
        let mut cache = split_storage_cache(TestBufferCacheRuntime::default());
        cache.update_storage_buffers(0);
        let binding = cache.current_channel_state().unwrap().storage_buffers[0][0];
        assert_eq!(binding.segment_count, 0);
        assert!(cache.graphics_segments.is_empty());

        cache.bind_host_graphics_storage_buffers(0);
        assert!(cache.runtime.multi_range_binds.is_empty());
        assert_eq!(cache.runtime.storage_binds.len(), 1);
        assert_eq!(cache.runtime.storage_binds[0].1, 0x2000);
    }

    /// Written storage buffers only use multi-range when the runtime can alias
    /// the sources (sparse); gathered copies would lose the writes.
    #[test]
    fn written_split_storage_buffer_requires_sparse_sources() {
        let mut cache = split_storage_cache(TestBufferCacheRuntime::with_multi_range(false));
        cache.current_channel_state_mut().unwrap().written_storage_buffers[0] = 1;
        cache.update_storage_buffers(0);
        assert_eq!(
            cache.current_channel_state().unwrap().storage_buffers[0][0].segment_count,
            0
        );

        let mut cache = split_storage_cache(TestBufferCacheRuntime::with_multi_range(true));
        cache.current_channel_state_mut().unwrap().written_storage_buffers[0] = 1;
        cache.update_storage_buffers(0);
        assert_eq!(
            cache.current_channel_state().unwrap().storage_buffers[0][0].segment_count,
            2
        );
        cache.bind_host_graphics_storage_buffers(0);
        assert_eq!(cache.runtime.multi_range_binds, vec![((3u64 << 48) ^ 0x1_0000, true)]);
    }

    #[test]
    fn deleting_a_buffer_notifies_the_runtime_before_unbinding() {
        let mut cache = split_storage_cache(TestBufferCacheRuntime::with_multi_range(false));
        cache.update_storage_buffers(0);
        let segment_buffer = cache.graphics_segments[0].buffer_id;
        let raw = cache.slot_buffers[segment_buffer].raw_handle();
        cache.delete_buffer(segment_buffer, false);
        assert_eq!(cache.runtime.deleted_buffers, vec![raw]);
    }

    #[test]
    fn disabled_transform_feedback_does_not_mark_stale_bindings_written() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut owner = ChannelState::new(21);
        owner.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        cache.create_channel(&owner);
        cache.bind_to_channel(owner.bind_id);
        let address = 0x3_0000;
        let size = 0x200;
        let buffer_id = cache.create_buffer(address, 0x1000, false);
        cache.slot_buffers[buffer_id].reset_usage_tracking();
        cache
            .current_channel_state_mut()
            .unwrap()
            .transform_feedback_buffers[0] = Binding {
            device_addr: address,
            size,
            buffer_id,
            ..NULL_BINDING
        };

        cache.bind_host_transform_feedback_buffers();

        assert!(!cache.is_region_gpu_modified(address, size as usize));
        assert!(!cache.slot_buffers[buffer_id].is_region_used(0, size as u64));
    }

    #[test]
    fn test_on_cpu_write_unregistered() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        // An unregistered region should return false (no GPU data to flush).
        let result = cache.on_cpu_write(0x20000, 0x100);
        assert!(!result);
    }

    #[test]
    fn inactive_channel_resolves_its_uniform_again_after_slot_reuse() {
        let tracker = DummyTracker;
        let mut first = ChannelState::new(1);
        let mut second = ChannelState::new(2);
        first.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        second.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        cache.create_channel(&first);
        cache.create_channel(&second);
        cache.bind_to_channel(2);
        let old = cache.create_buffer(0x10000, 0x1000, false);
        let binding = Binding { buffer_id: old, device_addr: 0x10800, size: 0x100, ..NULL_BINDING };
        let other = cache.current_channel_state_mut().unwrap();
        other.enabled_uniform_buffer_masks[4] = 1;
        other.uniform_buffers[4][0] = binding;
        other.vertex_buffers[2] = binding;
        other.index_buffer = binding;
        other.count_buffer_binding = binding;
        other.indirect_buffer_binding = binding;
        other.texture_buffers[0][0].buffer_id = old;
        other.compute_texture_buffers[0].buffer_id = old;
        second.maxwell_3d.as_mut().unwrap().dirty_flags_mut().fill(false);

        cache.bind_to_channel(1);
        let unrelated = cache.create_buffer(0x50000, 0x1000, false);
        let live = Binding { buffer_id: unrelated, device_addr: 0x50000, ..binding };
        cache.current_channel_state_mut().unwrap().vertex_buffers[2] = live;
        cache.update_vertex_buffer_slot(2, live);
        cache.delete_buffer(old, true);
        assert_eq!(cache.vertex_buffer_slot(2).buffer_id, unrelated);
        assert_eq!(cache.create_buffer(0x30000, 0x1000, false), old);

        cache.bind_to_channel(2);
        let other = cache.current_channel_state().unwrap();
        assert_eq!(other.uniform_buffers[4][0].buffer_id, NULL_BUFFER_ID);
        assert_eq!(other.uniform_buffers[4][0].device_addr, binding.device_addr);
        assert_eq!(other.texture_buffers[0][0].buffer_id, NULL_BUFFER_ID);
        assert_eq!(other.compute_texture_buffers[0].buffer_id, NULL_BUFFER_ID);
        assert_eq!(other.count_buffer_binding.buffer_id, NULL_BUFFER_ID);
        assert_eq!(other.indirect_buffer_binding.buffer_id, NULL_BUFFER_ID);
        assert!(cache.is_geometry_dirty(DirtyFlag::IndexBuffer));
        assert!(cache.is_geometry_dirty(DirtyFlag::VertexBuffer(2)));
        assert!(!cache.is_geometry_dirty(DirtyFlag::VertexBuffer(1)));
        cache.update_uniform_buffers(4);
        let resolved = cache.current_channel_state().unwrap().uniform_buffers[4][0].buffer_id;
        assert_ne!(resolved, old);
        assert_ne!(resolved, NULL_BUFFER_ID);
        assert!(cache.slot_buffers[resolved].is_in_bounds(binding.device_addr, binding.size.into()));
    }

    #[test]
    fn delete_buffer_replaces_channel_references_with_null_buffer() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut owner = ChannelState::new(1);
        owner.maxwell_3d = Some(Box::new(Maxwell3D::new()));
        cache.create_channel(&owner);
        cache.bind_to_channel(owner.bind_id);
        let buffer_id = cache.create_buffer(0x10000, 0x1000, false);
        let channel = cache.current_channel_state_mut().unwrap();
        channel.index_buffer.buffer_id = buffer_id;
        channel.vertex_buffers[0].buffer_id = buffer_id;
        channel.vertex_buffers[7].buffer_id = buffer_id;
        channel.uniform_buffers[0][0].buffer_id = buffer_id;
        channel.storage_buffers[0][0].buffer_id = buffer_id;
        let vertex_0 = channel.vertex_buffers[0];
        let vertex_7 = channel.vertex_buffers[7];
        cache.update_vertex_buffer_slot(0, vertex_0);
        cache.update_vertex_buffer_slot(7, vertex_7);

        cache.delete_buffer(buffer_id, true);

        let channel = cache.current_channel_state().unwrap();
        assert_eq!(channel.index_buffer.buffer_id, NULL_BUFFER_ID);
        assert_eq!(channel.vertex_buffers[0].buffer_id, NULL_BUFFER_ID);
        assert_eq!(channel.vertex_buffers[7].buffer_id, NULL_BUFFER_ID);
        assert_eq!(channel.uniform_buffers[0][0].buffer_id, NULL_BUFFER_ID);
        assert_eq!(channel.storage_buffers[0][0].buffer_id, NULL_BUFFER_ID);
        let dirty = owner.maxwell_3d.as_ref().unwrap().dirty_flags();
        assert!(dirty[crate::dirty_flags::flags::INDEX_BUFFER as usize]);
        assert!(dirty[crate::dirty_flags::flags::VERTEX_BUFFERS as usize]);
        assert!(dirty[crate::dirty_flags::flags::VERTEX_BUFFER0 as usize]);
        assert!(dirty[crate::dirty_flags::flags::VERTEX_BUFFER0 as usize + 7]);
        assert_eq!(cache.enabled_vertex_buffers_mask & ((1 << 0) | (1 << 7)), 0);
        assert_eq!(cache.vertex_buffer_slot(0).buffer_id, NULL_BUFFER_ID);
        assert_eq!(cache.vertex_buffer_slot(7).buffer_id, NULL_BUFFER_ID);
    }

    #[test]
    fn native_vertex_buffer_size_matches_upstream_in_both_resolution_paths() {
        use crate::engines::maxwell_3d::{VERTEX_STREAM_BASE, VERTEX_STREAM_LIMIT_BASE};
        for resolver in [false, true] {
            for (native, enabled, native_size, expected) in [
                (true, true, 96u64, 96),
                (false, true, 96, 256),
                (true, true, 0, 0),
                (true, false, 0x1_0000_0060, 0),
            ] {
                let tracker = DummyTracker;
                let mut cache = BufferCache::<TestParams, DummyTracker>::new(
                    &tracker, TestBufferCacheRuntime::default(),
                );
                let mut owner = ChannelState::new(1);
                let mut engine = Box::new(Maxwell3D::new());
                engine.set_native_macro_context(Some(std::sync::Arc::new(
                    parking_lot::ReentrantMutex::new(std::cell::RefCell::new(
                        crate::r#macro::NativeMacroContext::default(),
                    )),
                )));
                engine.set_native_turing_macro_mode(native);
                engine.regs[VERTEX_STREAM_BASE as usize] = (u32::from(enabled) << 12) | 32;
                engine.regs[VERTEX_STREAM_BASE as usize + 2] = 0x10000;
                engine.regs[VERTEX_STREAM_LIMIT_BASE as usize + 1] = 0x100ff;
                engine.regs[0x600 / 4] = (native_size >> 32) as u32;
                engine.regs[0x600 / 4 + 1] = native_size as u32;
                engine.dirty_flags_mut()[crate::dirty_flags::flags::VERTEX_BUFFER0 as usize] = true;
                owner.maxwell_3d = Some(engine);
                cache.create_channel(&owner);
                cache.bind_to_channel(owner.bind_id);
                cache.set_gpu_memory(Box::new(IdentityGpuMemory));
                if resolver {
                    cache.update_vertex_buffer_with_gpu_resolver(
                        0, &mut |addr| { assert_eq!(addr, 0x10000); Some(addr) },
                        &mut |end| { assert_eq!(end, 0x10000 + u64::from(expected)); true },
                        &mut |_, _| panic!("small vertex stream must not scan mappings"),
                    );
                } else {
                    cache.update_vertex_buffer(0);
                }
                let binding = cache.current_channel_state().unwrap().vertex_buffers[0];
                assert_eq!(binding.size, expected);
                assert_eq!(binding.device_addr, if expected == 0 { 0 } else { 0x10000 });
                assert_eq!(cache.vertex_buffer_slot(0).size, expected);
            }
        }
    }

    #[test]
    fn native_vertex_buffer_oversize_is_rejected_before_translation() {
        use crate::engines::maxwell_3d::VERTEX_STREAM_BASE;
        for resolver in [false, true] {
            let tracker = DummyTracker;
            let mut cache = BufferCache::<TestParams, DummyTracker>::new(
                &tracker, TestBufferCacheRuntime::default(),
            );
            let mut owner = ChannelState::new(1);
            let mut engine = Box::new(Maxwell3D::new());
            engine.set_native_turing_macro_mode(true);
            engine.regs[VERTEX_STREAM_BASE as usize] = 1 << 12;
            engine.regs[0x600 / 4] = 1;
            engine.dirty_flags_mut()[crate::dirty_flags::flags::VERTEX_BUFFER0 as usize] = true;
            owner.maxwell_3d = Some(engine);
            cache.create_channel(&owner);
            cache.bind_to_channel(owner.bind_id);
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if resolver {
                    cache.update_vertex_buffer_with_gpu_resolver(
                        0, &mut |_| panic!("translation before validation"),
                        &mut |_| panic!("range check before validation"),
                        &mut |_, _| panic!("mapping scan before validation"),
                    );
                } else {
                    cache.update_vertex_buffer(0);
                }
            })).expect_err("enabled native sizes above u32 must fail");
            let message = failure.downcast_ref::<&str>().copied()
                .or_else(|| failure.downcast_ref::<String>().map(String::as_str));
            assert_eq!(message, Some("Native vertex stream exceeds supported 32-bit buffer size"));
        }
    }

    #[test]
    fn update_vertex_buffer_slot_matches_upstream_mask_and_serial_contract() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let buffer_id = cache.create_buffer(0x10000, 0x1000, false);
        let binding = Binding {
            device_addr: 0x10100,
            size: 0x80,
            buffer_id,
            ..NULL_BINDING
        };

        cache.update_vertex_buffer_slot(3, binding);
        assert_eq!(cache.vertex_buffers_serial, 1);
        assert_eq!(cache.enabled_vertex_buffers_mask, 1 << 3);
        assert_eq!(cache.vertex_buffer_slot(3).device_addr, binding.device_addr);

        cache.update_vertex_buffer_slot(
            3,
            Binding {
                buffer_id: NULL_BUFFER_ID,
                ..binding
            },
        );
        assert_eq!(cache.vertex_buffers_serial, 1);
        assert_eq!(cache.enabled_vertex_buffers_mask, 0);

        cache.update_vertex_buffer_slot(
            3,
            Binding {
                size: binding.size + 1,
                ..binding
            },
        );
        assert_eq!(cache.vertex_buffers_serial, 2);
        assert_eq!(cache.enabled_vertex_buffers_mask, 1 << 3);
    }

    #[test]
    fn stream_leap_rescans_buffers_in_expanded_left_range() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let left = cache.create_buffer(0x00A0_0000, 0x1_0000, false);
        let right = cache.create_buffer(0x0120_0000, 0x2_0000, false);
        cache.slot_buffers[right].increase_stream_score(STREAM_LEAP_THRESHOLD + 1);

        let overlap = cache.resolve_overlaps(0x0120_0000, 0x1_0000);

        assert!(overlap.has_stream_leap);
        assert_eq!(overlap.begin, 0x00A0_0000);
        assert!(overlap.ids.contains(&right));
        assert!(
            overlap.ids.contains(&left),
            "the expanded left range must be rescanned so its buffer is copied"
        );
        assert!(cache.slot_buffers[left].is_picked());
        assert!(cache.slot_buffers[right].is_picked());
    }

    fn completed_cpu_writes_preserve_gpu_bytes_in_shared_pages<const MAPPED: bool>() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams<MAPPED>, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let memory = Arc::new(parking_lot::Mutex::new(vec![0x11; 0x2_0000]));
        cache.set_device_memory(Box::new(SharedDeviceMemory {
            bytes: Arc::clone(&memory),
        }));
        let base = 0x1_0000;
        let size = 0x2000;
        let id = cache.create_buffer(base, size as u32, false);
        cache.synchronize_buffer(id, base, size as u32);
        // GPU-only output straddles two pages; CPU backing remains stale.
        cache.slot_buffers[id].immediate_upload(0x800, &[0xa5; 0x1000]);
        cache.mark_written_buffer(id, base + 0x800, 0x1000, false);
        let mut expected = vec![0x11; size];
        expected[0x800..0x1800].fill(0xa5);
        for (offset, amount, value) in [
            (0x100, 0x100, 0x22),
            (0x1900, 0x100, 0x33),
            (0x880, 32, 0x44),
        ] {
            memory.lock()[base as usize + offset..base as usize + offset + amount]
                .fill(value);
            // This is a completed write from the GPU dirty-memory drain,
            // not an invalidation performed before a CPU store.
            cache.cached_write_memory(base + offset as u64, amount as u64);
            expected[offset..offset + amount].fill(value);
        }
        // Later geometry synchronization must not reupload stale neighboring
        // CPU bytes simply because they share a page with the small writes.
        cache.synchronize_buffer(id, base, size as u32);
        let mut observed = vec![0; size];
        cache.slot_buffers[id].immediate_download(0, &mut observed);
        assert_eq!(observed, expected);
        assert!(cache.is_region_gpu_modified(base + 0x800, 0x80));
        assert!(!cache.is_region_gpu_modified(base + 0x880, 32));
        cache.download_buffer_memory_range(id, base, size as u64);
        assert_eq!(&memory.lock()[base as usize..base as usize + size], &expected);
    }

    #[test]
    fn completed_cpu_writes_preserve_gpu_neighbors_immediate() {
        completed_cpu_writes_preserve_gpu_bytes_in_shared_pages::<false>();
    }

    #[test]
    fn discard_and_cpu_write_clear_only_the_exact_gpu_owned_bytes() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
        let base = 0x10000;
        cache.create_buffer(base, 0x1000, false);
        cache.gpu_modified_ranges.add(base, 128);
        cache.uncommitted_gpu_modified_ranges.add(base, 128);
        cache.obtain_cpu_buffer(base + 17, 7, ObtainBufferSynchronize::NoSynchronize, ObtainBufferOperation::DiscardWrite);
        assert!(cache.is_region_gpu_modified(base + 16, 1));
        assert!(!cache.is_region_gpu_modified(base + 17, 7));
        assert!(cache.is_region_gpu_modified(base + 24, 1));
        // No coarse GPU bit is set: byte-granular ownership must still be cleared.
        assert!(!cache.memory_tracker.is_region_gpu_modified(base + 50, 4));
        cache.write_memory(base + 50, 4);
        assert!(!cache.is_region_gpu_modified(base + 50, 4));
        assert!(cache.is_region_gpu_modified(base + 49, 1));
        assert!(cache.is_region_gpu_modified(base + 54, 1));
    }

    fn cpu_upload_skips_gpu_subranges<const MAPPED: bool>() {
        for ranges in [vec![(0x20usize, 0x30usize), (0x100, 0x20), (0xff0, 0x10)], vec![(0, 0x1000)]] {
            let tracker = DummyTracker;
            let mut cache = BufferCache::<TestParams<MAPPED>, DummyTracker>::new(&tracker, TestBufferCacheRuntime::default());
            cache.set_device_memory(Box::new(ImmediateDeviceMemory {
                bytes: vec![0x11; 0x20000],
                expose_pointer: true,
            }));
            let base = 0x10000;
            let id = cache.create_buffer(base, 0x1000, false);
            cache.synchronize_buffer(id, base, 0x1000);
            let mut expected = vec![0x22; 0x1000];
            for &(offset, length) in &ranges {
                cache.slot_buffers[id].immediate_upload(offset as u64, &vec![0xa5; length]);
                cache.mark_written_buffer(id, base + offset as u64, length as u32, false);
                expected[offset..offset + length].fill(0xa5);
            }
            // Dirty CPU pages still include stale bytes belonging exclusively to GPU.
            cache.set_device_memory(Box::new(ImmediateDeviceMemory {
                bytes: vec![0x22; 0x20000],
                expose_pointer: true,
            }));
            cache.memory_tracker.mark_region_as_cpu_modified(base, 0x1000);
            let clean = cache.synchronize_buffer(id, base, 0x1000);
            assert_eq!(clean, ranges == vec![(0, 0x1000)]);
            let mut observed = vec![0; 0x1000];
            cache.slot_buffers[id].immediate_download(0, &mut observed);
            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn page_upload_preserves_gpu_subranges_immediate() { cpu_upload_skips_gpu_subranges::<false>(); }

    #[test]
    fn page_upload_preserves_gpu_subranges_mapped() { cpu_upload_skips_gpu_subranges::<true>(); }

    #[test]
    fn completed_cpu_writes_preserve_gpu_neighbors_mapped() {
        completed_cpu_writes_preserve_gpu_bytes_in_shared_pages::<true>();
    }

    #[test]
    fn synchronous_download_is_not_disabled_by_the_unused_upstream_debug_constant() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let guest_bytes = std::sync::Arc::new(parking_lot::Mutex::new(vec![0; 0x2_0000]));
        cache.set_device_memory(Box::new(SharedDeviceMemory {
            bytes: std::sync::Arc::clone(&guest_bytes),
        }));

        let device_addr = 0x1_0080;
        let payload = [0x12, 0x34, 0x56, 0x78];
        let buffer_id = cache.create_buffer(device_addr, payload.len() as u32, false);
        let offset = cache.slot_buffers[buffer_id].offset(device_addr);
        cache.slot_buffers[buffer_id].immediate_upload(u64::from(offset), &payload);
        cache
            .memory_tracker
            .unmark_region_as_cpu_modified(device_addr, payload.len() as u64);
        cache
            .memory_tracker
            .mark_region_as_gpu_modified(device_addr, payload.len() as u64);
        cache.gpu_modified_ranges.add(device_addr, payload.len());

        cache.download_buffer_memory_range(buffer_id, device_addr, payload.len() as u64);

        assert_eq!(
            &guest_bytes.lock()[device_addr as usize..device_addr as usize + payload.len()],
            &payload
        );
    }

    #[test]
    fn for_each_buffer_in_range_visits_a_multi_page_buffer_once() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let buffer_id = cache.create_buffer(0x10_0000, 3 * CACHING_PAGESIZE as u32, false);
        let mut visited: SmallVec<[BufferId; 4]> = SmallVec::new();

        cache.for_each_buffer_in_range(0x10_1000, 2 * CACHING_PAGESIZE, |id, _| {
            visited.push(id);
        });

        assert_eq!(visited.as_slice(), &[buffer_id]);
    }

    #[test]
    fn commit_async_flushes_subtracts_later_ranges_and_queues_empty_fence_slot() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let mut earlier = RangeSet::new();
        earlier.add(0x10_0000, 0x3000);
        let mut later = RangeSet::new();
        later.add(0x10_1000, 0x1000);
        cache.committed_gpu_modified_ranges.push_back(earlier);
        cache.committed_gpu_modified_ranges.push_back(later);

        cache.commit_async_flushes_high();

        assert!(cache.committed_gpu_modified_ranges.is_empty());
        assert_eq!(cache.async_buffers.len(), 1);
        assert!(cache.async_buffers.front().unwrap().is_none());
    }

    #[test]
    fn test_get_flush_area() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let area = cache.get_flush_area(0x1234, 0x100);
        assert!(area.is_some());
        let a = area.unwrap();
        // Should be aligned to DEVICE_PAGESIZE (4096).
        assert_eq!(a.start_address % DEVICE_PAGESIZE, 0);
        assert_eq!(a.end_address % DEVICE_PAGESIZE, 0);
        assert!(a.start_address <= 0x1234);
        assert!(a.end_address >= 0x1234 + 0x100);
    }

    #[test]
    fn accumulated_flushes_still_require_a_real_fence() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        // Add something to uncommitted ranges.
        cache.uncommitted_gpu_modified_ranges.add(0x1000, 0x1000);
        assert!(cache.has_uncommitted_flushes());
        cache.accumulate_flushes();
        assert!(
            cache.has_uncommitted_flushes(),
            "SignalOrdering must not make the next fence stubbed"
        );
        cache.committed_gpu_modified_ranges.clear();
        assert!(!cache.has_uncommitted_flushes());
        // Upstream ShouldWaitAsyncFlushes checks the committed async buffer
        // queue, not committed_gpu_modified_ranges directly.
        assert!(!cache.should_wait_async_flushes());
    }

    #[test]
    fn test_disable_graphics_uniform_buffer() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        bind_test_channel(&mut cache, 1);
        cache.disable_graphics_uniform_buffer(0, 0);
        let cs = cache.current_channel_state().unwrap();
        assert_eq!(cs.uniform_buffers[0][0].device_addr, 0);
        assert_eq!(cs.uniform_buffers[0][0].buffer_id, NULL_BUFFER_ID);
    }

    #[test]
    fn test_unbind_graphics_storage_buffers() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::with_dynamic_storage_limit(8),
        );
        bind_test_channel(&mut cache, 1);
        if let Some(cs) = cache.current_channel_state_mut() {
            cs.enabled_storage_buffers[0] = 0xFF;
            cs.written_storage_buffers[0] = 0x0F;
            cs.total_graphics_storage_buffers = 8;
        }
        cache.unbind_graphics_storage_buffers(0);
        let cs = cache.current_channel_state().unwrap();
        assert_eq!(cs.enabled_storage_buffers[0], 0);
        assert_eq!(cs.written_storage_buffers[0], 0);
        assert_eq!(cs.total_graphics_storage_buffers, 0);
    }

    #[test]
    fn test_unbind_compute_storage_buffers() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::with_dynamic_storage_limit(8),
        );
        bind_test_channel(&mut cache, 1);
        if let Some(cs) = cache.current_channel_state_mut() {
            cs.enabled_compute_storage_buffers = 0xFF;
            cs.written_compute_storage_buffers = 0x0F;
            cs.total_compute_storage_buffers = 8;
        }
        cache.unbind_compute_storage_buffers();
        let cs = cache.current_channel_state().unwrap();
        assert_eq!(cs.enabled_compute_storage_buffers, 0);
        assert_eq!(cs.written_compute_storage_buffers, 0);
        assert_eq!(cs.total_compute_storage_buffers, 0);
    }

    #[test]
    fn dynamic_storage_buffer_limit_rejects_new_graphics_and_compute_bindings() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::with_dynamic_storage_limit(1),
        );
        bind_test_channel(&mut cache, 1);
        {
            let cs = cache.current_channel_state_mut().unwrap();
            cs.total_graphics_storage_buffers = 1;
            cs.total_compute_storage_buffers = 1;
        }

        assert!(!cache.bind_graphics_storage_buffer(0, 0, 0, 0, false, u32::MAX));
        cache.bind_compute_storage_buffer(0, 0, 0, false, u32::MAX, &Default::default());

        let cs = cache.current_channel_state().unwrap();
        assert_eq!(cs.enabled_storage_buffers[0], 0);
        assert_eq!(cs.written_storage_buffers[0], 0);
        assert_eq!(cs.total_graphics_storage_buffers, 1);
        assert_eq!(cs.enabled_compute_storage_buffers, 0);
        assert_eq!(cs.written_compute_storage_buffers, 0);
        assert_eq!(cs.total_compute_storage_buffers, 1);
    }

    #[test]
    fn test_range_subtract() {
        let mut rs = RangeSet::new();
        rs.add(0, 100);
        rs.subtract(20, 30);
        // Should split into [0, 20) and [50, 100).
        let mut result = Vec::new();
        rs.for_each(|s, e| result.push((s, e)));
        assert_eq!(result, vec![(0, 20), (50, 100)]);
    }

    #[test]
    fn test_range_subtract_full_removal() {
        let mut rs = RangeSet::new();
        rs.add(10, 40);
        rs.subtract(0, 100);
        assert!(rs.empty());
    }

    #[test]
    fn test_is_region_registered_empty() {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        assert!(!cache.is_region_registered(0x1000, 0x100));
    }

    #[test]
    fn test_find_buffer_null_addr() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let id = cache.find_buffer(0, 0x100, false);
        assert_eq!(id, NULL_BUFFER_ID);
    }

    #[test]
    fn test_create_and_find_buffer() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let addr = 0x0001_0000u64;
        let size = 0x1000u32;
        let id1 = cache.find_buffer(addr, size, false);
        // Finding again should return the same buffer.
        let id2 = cache.find_buffer(addr, size, false);
        assert_eq!(id1, id2);
        assert_ne!(id1, NULL_BUFFER_ID);
        assert_eq!(cache.slot_buffers[id1].raw_handle(), 0);
    }

    fn test_storage_binding(next_qword: u64, cbuf_index: u32) -> Binding {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        let ssbo_addr = 0x8000;
        let gpu_addr = 0x1234u64;
        cache.storage_buffer_binding_with_gpu_reader(
            ssbo_addr,
            cbuf_index,
            true,
            false, false, false,
            Some,
            |_| 0x1000,
            |_, size| size,
            |address, output| {
                let value = if address == ssbo_addr {
                    gpu_addr
                } else if address == ssbo_addr + 8 {
                    next_qword
                } else {
                    return false;
                };
                output.copy_from_slice(&value.to_le_bytes()[..output.len()]);
                true
            },
        )
    }

    #[test]
    fn storage_binding_distinguishes_native_pointers_from_legacy_descriptors() {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default());
        let bind = |native, table, compute, written, next: u64, layout: u64, continuous: u64| {
            let mut size_reads = 0;
            let binding = cache.storage_buffer_binding_with_gpu_reader(
                0x8000, 0, written, native, table, compute,
                Some, |_| layout, |_, size| size.min(continuous),
                |address, out| {
                    let value = if address == 0x8000 { 0x20000u64 } else {
                        assert_eq!(address, 0x8008);
                        size_reads += 1;
                        next
                    };
                    out.copy_from_slice(&value.to_le_bytes());
                    true
                });
            (binding.size, size_reads)
        };
        let mib = 1024 * 1024;
        // Legacy written sizes still use the descriptor; large mappings do not wrap u32.
        assert_eq!(bind(false, false, false, true, 128, 16 * mib, u64::MAX), (128, 1));
        assert_eq!(bind(false, false, false, true, 128, 1 << 32, u64::MAX), (128, 1));
        // Native stores and graphics reads must not inspect the adjacent scalar as a size.
        assert_eq!(bind(true, false, true, true, 128, 16 * mib, u64::MAX), (8 * mib as u32, 0));
        assert_eq!(bind(true, false, false, false, 128, 16 * mib, u64::MAX), (8 * mib as u32, 0));
        assert_eq!(bind(true, false, true, false, 128, 16 * mib, u64::MAX), (8 * mib as u32, 1));
        assert_eq!(bind(true, false, true, false, 12 * mib, 16 * mib, u64::MAX), (12 * mib as u32, 1));
        // Native bindings stop at mapping discontinuities before alignment/dirty tracking.
        assert_eq!(bind(true, false, true, true, 128, 16 * mib, 4096), (4096, 0));
        // Read-only object tables can exceed 8 MiB but reserve host alignment headroom.
        assert_eq!(bind(true, true, true, false, 128, 16 * mib, u64::MAX), (16 * mib as u32, 0));
        assert_eq!(bind(true, true, true, false, 128, 2 << 30, u64::MAX), ((1 << 30) - 65536, 0));
    }

    #[test]
    #[should_panic(expected = "Unaligned storage buffer address not found for cbuf index 3")]
    fn storage_buffer_asserts_inconsistent_unaligned_mapping_like_upstream() {
        let tracker = DummyTracker;
        let cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker, TestBufferCacheRuntime::default(),
        );
        cache.storage_buffer_binding_with_gpu_reader(
            0x8000, 3, false, false, false, false,
            |address| (address == 0x1200).then_some(address),
            |_| 0x1000,
            |_, size| size,
            |address, output| {
                let value: u64 = if address == 0x8000 { 0x1234 } else { 0x80 };
                output.copy_from_slice(&value.to_le_bytes());
                true
            },
        );
    }

    #[test]
    fn storage_buffer_packed_size_applies_to_every_cbuf_index() {
        let binding = test_storage_binding(0x80, 9);
        assert_eq!(binding.device_addr, 0x1200);
        assert_eq!(binding.size, 0x34 + 0x80);
    }

    #[test]
    fn storage_buffer_rejects_packed_size_with_nonzero_high_qword() {
        let binding = test_storage_binding((1u64 << 32) | 0x80, 0);
        assert_eq!(binding.device_addr, 0x1200);
        assert_eq!(binding.size, 0x34 + 0x1000);
    }

    #[test]
    fn storage_buffer_rejects_packed_size_larger_than_mapping() {
        let binding = test_storage_binding(0x2000, 0);
        assert_eq!(binding.device_addr, 0x1200);
        assert_eq!(binding.size, 0x34 + 0x1000);
    }

    #[test]
    fn test_inline_memory_unregistered() {
        let tracker = DummyTracker;
        let mut cache = BufferCache::<TestParams, DummyTracker>::new(
            &tracker,
            TestBufferCacheRuntime::default(),
        );
        // Unregistered region should return false.
        let result = cache.inline_memory(0x5000, 0x10, &[0u8; 16]);
        assert!(!result);
    }

    // -- Async read-back (Lichii read downloads, DIFF.md 2026-11-15) --

    type ReadCache = BufferCache<TestParams<true>, DummyTracker>;

    const READ_BASE: u64 = 0x1_0000;
    const READ_SIZE: u64 = 0x2000;

    /// A cache whose buffer at READ_BASE holds `gpu_byte` everywhere, all of
    /// it GPU-modified, while guest memory holds `guest_byte`.
    fn read_cache(
        tracker: &DummyTracker,
        gpu_byte: u8,
        guest_byte: u8,
    ) -> (ReadCache, Arc<parking_lot::Mutex<Vec<u8>>>, BufferId) {
        let mut cache = ReadCache::new(tracker, TestBufferCacheRuntime::default());
        let guest = Arc::new(parking_lot::Mutex::new(vec![guest_byte; 0x4_0000]));
        cache.set_device_memory(Box::new(SharedDeviceMemory { bytes: Arc::clone(&guest) }));
        let buffer_id = cache.create_buffer(READ_BASE, READ_SIZE as u32, false);
        let offset = cache.slot_buffers[buffer_id].offset(READ_BASE);
        cache.slot_buffers[buffer_id]
            .immediate_upload(u64::from(offset), &vec![gpu_byte; READ_SIZE as usize]);
        gpu_write(&mut cache, READ_BASE, READ_SIZE);
        (cache, guest, buffer_id)
    }

    /// What `mark_written_buffer` records for a GPU write.
    fn gpu_write(cache: &mut ReadCache, address: u64, size: u64) {
        cache.outdate_read_downloads(address, size);
        cache.memory_tracker.unmark_region_as_cpu_modified(address, size);
        cache.memory_tracker.mark_region_as_gpu_modified(address, size);
        cache.gpu_modified_ranges.add(address, size as usize);
    }

    fn set_buffer_bytes(cache: &mut ReadCache, buffer_id: BufferId, address: u64, bytes: &[u8]) {
        let offset = cache.slot_buffers[buffer_id].offset(address);
        cache.slot_buffers[buffer_id].immediate_upload(u64::from(offset), bytes);
    }

    fn finish(cache: &mut ReadCache, address: u64, size: u64) -> Option<u64> {
        unsafe { ReadCache::finish_read_downloads(cache as *mut ReadCache, address, size) }
    }

    fn guest_range(guest: &Arc<parking_lot::Mutex<Vec<u8>>>, address: u64, size: u64) -> Vec<u8> {
        guest.lock()[address as usize..(address + size) as usize].to_vec()
    }

    /// Lichii Nx2NoteListWrite / Nx2CopyListPages / Nx2ReadListCopy /
    /// Nx2NoteListSynced / Nx2NoteListHostWrite (commit 8f1435f8db): the front
    /// reads a command list page from the copy made after the dispatch that
    /// wrote it (waiting for its tick if the GPU isn't past it), from guest
    /// memory while no GPU write came since the page was flushed, and from
    /// neither (Unknown: drain and flush) once a draw or a host write made
    /// the copy stale.
    #[test]
    fn nx2_command_list_pages_are_read_from_their_copy_or_guest_memory() {
        const CHILD: &str = "RUZU_NX2_LIST_COPY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The command list page bitmap is process-wide.
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--test-threads=1"])
                .env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let tracker = DummyTracker;
        let (mut cache, _guest, buffer_id) = read_cache(&tracker, 0, 0x11);
        let pattern: Vec<u8> = (0..READ_SIZE).map(|i| (i * 5 + 1) as u8).collect();
        set_buffer_bytes(&mut cache, buffer_id, READ_BASE, &pattern);
        let page = READ_BASE;
        let synced_page = READ_BASE + 0x1000;
        let mut out = [0u8; 12];
        assert_eq!(cache.nx2_read_list_copy(page + 0x10, &mut out), Nx2ListRead::Unknown);
        crate::nx2::nx2_mark_command_list_page(page);
        crate::nx2::nx2_mark_command_list_page(synced_page);

        // A dispatch writes the page: its copy goes in the current tick.
        cache.runtime.current_tick = 3;
        cache.runtime.completed_tick = 2;
        cache.nx2_collect_list_copies(true);
        cache.nx2_note_list_write(buffer_id, page + 0x10, 4);
        assert!(cache.nx2_copy_list_pages(3));
        cache.nx2_collect_list_copies(false);
        assert_eq!(cache.nx2_read_list_copy(page + 0x10, &mut out), Nx2ListRead::Copied);
        assert_eq!(out[..], pattern[0x10..0x1c]);
        // The GPU was not past tick 3: the front waited for it.
        assert_eq!(*cache.runtime.host_read_waits.lock(), vec![3]);
        // A read across the page's end is not the page's.
        let mut across = [0u8; 8];
        assert_eq!(cache.nx2_read_list_copy(page + 0xffc, &mut across), Nx2ListRead::Unknown);

        // A draw's write (outside a dispatch or copy) makes the page drain for good.
        cache.nx2_note_list_write(buffer_id, page + 0x10, 4);
        assert_eq!(cache.nx2_read_list_copy(page + 0x10, &mut out), Nx2ListRead::Unknown);
        cache.nx2_note_list_synced(page);
        assert_eq!(cache.nx2_read_list_copy(page + 0x10, &mut out), Nx2ListRead::Unknown);

        // A page flushed whole and written by no GPU work since: guest memory.
        cache.nx2_note_list_synced(synced_page);
        assert_eq!(cache.nx2_read_list_copy(synced_page + 0x20, &mut out), Nx2ListRead::Synced);
        // CPU and inline writes reach guest memory: still synced.
        cache.nx2_note_list_host_write(synced_page + 0x20, 4);
        assert_eq!(cache.nx2_read_list_copy(synced_page + 0x20, &mut out), Nx2ListRead::Synced);
        // A dispatch writes it: its copy, already done on the GPU (no wait).
        cache.runtime.completed_tick = 4;
        cache.nx2_collect_list_copies(true);
        cache.nx2_note_list_write(buffer_id, synced_page + 0x20, 4);
        assert!(cache.nx2_copy_list_pages(4));
        cache.nx2_collect_list_copies(false);
        assert_eq!(cache.nx2_read_list_copy(synced_page + 0x20, &mut out), Nx2ListRead::Copied);
        assert_eq!(out[..], pattern[0x1020..0x102c]);
        assert_eq!(*cache.runtime.host_read_waits.lock(), vec![3]);
        // A host write after it: the copy no longer holds the page, and the
        // page was not synced since the dispatch.
        cache.nx2_note_list_host_write(synced_page + 0x20, 4);
        assert_eq!(cache.nx2_read_list_copy(synced_page + 0x20, &mut out), Nx2ListRead::Unknown);
        // A write while not collecting asks for no copy.
        cache.nx2_collect_list_copies(true);
        cache.nx2_collect_list_copies(false);
        assert!(!cache.nx2_copy_list_pages(5));
    }

    #[test]
    fn read_download_submits_without_waiting_and_the_reader_lands_it() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);

        cache.download_memory_for_read(READ_BASE + 0x100, 0x40);

        // The GPU thread submitted the copy and went on: no Finish, nothing in
        // guest memory yet, and the bytes stay GPU-modified until they land.
        assert_eq!(cache.runtime.host_read_submits, vec![1]);
        assert_eq!(cache.runtime.finish_count, 0);
        assert!(cache.runtime.host_read_waits.lock().is_empty());
        assert_eq!(guest_range(&guest, READ_BASE + 0x100, 0x40), vec![0x11; 0x40]);
        assert!(cache.is_region_gpu_modified(READ_BASE + 0x100, 0x40));

        // The reading thread waits for that submission, then lands it.
        assert!(finish(&mut cache, READ_BASE + 0x100, 0x40).is_some());
        assert_eq!(*cache.runtime.host_read_waits.lock(), vec![1]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x100, 0x40), vec![0xAB; 0x40]);
        assert!(!cache.is_region_gpu_modified(READ_BASE + 0x100, 0x40));
        assert!(cache.read_downloads.is_empty());
        assert_eq!(cache.async_buffers_death_ring.len(), 1);
        // Nothing left over the range.
        assert!(finish(&mut cache, READ_BASE + 0x100, 0x40).is_none());
    }

    #[test]
    fn read_download_lands_the_bytes_a_synchronous_flush_writes() {
        let tracker = DummyTracker;
        let pattern: Vec<u8> = (0..READ_SIZE).map(|i| (i * 7 + 3) as u8).collect();
        let mut results = Vec::new();
        for asynchronous in [false, true] {
            let (mut cache, guest, buffer_id) = read_cache(&tracker, 0, 0x5A);
            set_buffer_bytes(&mut cache, buffer_id, READ_BASE, &pattern);
            // Only part of the buffer is GPU-written.
            cache.gpu_modified_ranges.subtract(READ_BASE, READ_SIZE as usize);
            cache.gpu_modified_ranges.add(READ_BASE + 0x80, 0x180);
            cache.gpu_modified_ranges.add(READ_BASE + 0x1000, 0x10);
            if asynchronous {
                cache.download_memory_for_read(READ_BASE, READ_SIZE);
                finish(&mut cache, READ_BASE, READ_SIZE);
            } else {
                cache.download_memory(READ_BASE, READ_SIZE);
            }
            results.push((guest_range(&guest, 0, 0x4_0000), cache.is_region_gpu_modified(READ_BASE, READ_SIZE as usize)));
        }
        assert_eq!(results[0], results[1]);
        assert!(!results[1].1);
    }

    #[test]
    fn read_download_keeps_cpu_writes_applied_or_still_pending() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        let pending = Arc::new(parking_lot::Mutex::new(Vec::<(u64, usize)>::new()));
        let source = Arc::clone(&pending);
        cache.set_pending_cpu_writes(Arc::new(move |callback| {
            for &(address, size) in source.lock().iter() {
                callback(address, size);
            }
        }));

        cache.download_memory_for_read(READ_BASE, 0x200);
        // An applied guest write: its bytes are in guest memory and it cuts the
        // download (clear_replaced_download).
        guest.lock()[(READ_BASE + 0x40) as usize..(READ_BASE + 0x80) as usize].fill(0xC1);
        cache.write_memory(READ_BASE + 0x40, 0x40);
        // A write collected and not applied yet: the landing leaves it out.
        guest.lock()[(READ_BASE + 0x100) as usize..(READ_BASE + 0x140) as usize].fill(0xC2);
        pending.lock().push((READ_BASE + 0x100, 0x40));

        finish(&mut cache, READ_BASE, 0x200);

        assert_eq!(guest_range(&guest, READ_BASE, 0x40), vec![0xAB; 0x40]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x40, 0x40), vec![0xC1; 0x40]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x80, 0x80), vec![0xAB; 0x80]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x100, 0x40), vec![0xC2; 0x40]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x140, 0xC0), vec![0xAB; 0xC0]);
    }

    #[test]
    fn newer_gpu_write_keeps_its_range_gpu_modified_for_a_later_read() {
        let tracker = DummyTracker;
        let (mut cache, guest, buffer_id) = read_cache(&tracker, 0xAB, 0x11);

        cache.download_memory_for_read(READ_BASE, 0x100);
        // The GPU writes again after the download was taken.
        set_buffer_bytes(&mut cache, buffer_id, READ_BASE, &[0xCD; 0x100]);
        gpu_write(&mut cache, READ_BASE, 0x100);
        finish(&mut cache, READ_BASE, 0x100);

        // The older download still lands what a synchronous flush had left...
        assert_eq!(guest_range(&guest, READ_BASE, 0x100), vec![0xAB; 0x100]);
        // ...but the range stays GPU-modified, and the next read takes the
        // newer bytes.
        assert!(cache.is_region_gpu_modified(READ_BASE, 0x100));
        let area = cache.get_flush_area(READ_BASE, 0x100).unwrap();
        assert!(!area.preemtive && !area.in_flight);
        cache.download_memory_for_read(READ_BASE, 0x100);
        finish(&mut cache, READ_BASE, 0x100);
        assert_eq!(guest_range(&guest, READ_BASE, 0x100), vec![0xCD; 0x100]);
    }

    #[test]
    fn a_read_covered_by_a_pending_download_is_in_flight_until_the_host_gpu_ran_it() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        cache.download_memory_for_read(READ_BASE, READ_SIZE);

        let area = cache.get_flush_area(READ_BASE + 0x10, 4).unwrap();
        assert!(area.in_flight && !area.preemtive);
        assert_eq!((area.start_address, area.end_address), (READ_BASE, READ_BASE + 0x1000));
        assert_eq!(cache.runtime.host_read_submits.len(), 1);

        // Once the host GPU ran it, the area lookup lands it itself.
        cache.runtime.completed_tick = 1;
        let area = cache.get_flush_area(READ_BASE + 0x10, 4).unwrap();
        assert!(area.preemtive && !area.in_flight);
        assert_eq!(guest_range(&guest, READ_BASE, READ_SIZE), vec![0xAB; READ_SIZE as usize]);
        assert!(cache.runtime.host_read_waits.lock().is_empty());
    }

    #[test]
    fn read_downloads_land_oldest_first_and_once() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        // The tracker hands out whole GPU-modified pages, as for a
        // synchronous download: this takes the first page.
        cache.download_memory_for_read(READ_BASE, 0x100);
        assert_eq!(cache.read_downloads[0].copies[0].size, 0x1000);
        // An overlapping read takes only the bytes no download brings yet.
        cache.download_memory_for_read(READ_BASE + 0x800, 0x1000);
        assert_eq!(cache.read_downloads.len(), 2);
        assert_eq!(cache.read_downloads[1].copies.len(), 1);
        assert_eq!(cache.read_downloads[1].copies[0].src_offset, READ_BASE + 0x1000);
        assert_eq!(cache.read_downloads[1].copies[0].size, 0x1000);

        // Finishing the newer one waits for its tick only and lands both.
        finish(&mut cache, READ_BASE + 0x1000, 0x80);
        assert_eq!(*cache.runtime.host_read_waits.lock(), vec![2]);
        assert!(cache.read_downloads.is_empty());
        assert_eq!(guest_range(&guest, READ_BASE, READ_SIZE), vec![0xAB; READ_SIZE as usize]);
    }

    #[test]
    fn a_write_guest_memory_does_not_hold_yet_lands_the_read_download_first() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        cache.download_memory_for_read(READ_BASE, 0x100);
        // A discarded write (indirect arguments, DMA copy or clear): Lichii
        // ClearDownload lands the read's download before dropping the range.
        cache.clear_download(READ_BASE + 0x20, 0x20);
        cache.gpu_modified_ranges.subtract(READ_BASE + 0x20, 0x20);
        assert!(cache.read_downloads.is_empty());
        assert_eq!(guest_range(&guest, READ_BASE, 0x100), vec![0xAB; 0x100]);
    }

    #[test]
    fn a_gpu_side_write_supersedes_a_pending_read_download_without_waiting() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        cache.download_memory_for_read(READ_BASE, 0x100);
        // A semaphore release through the memory manager: newer than the
        // download, written to guest memory right after.
        cache.supersede_read_downloads(READ_BASE + 0x10, 4);
        guest.lock()[(READ_BASE + 0x10) as usize..(READ_BASE + 0x14) as usize].fill(0x5E);
        assert!(cache.runtime.host_read_waits.lock().is_empty());

        finish(&mut cache, READ_BASE, 0x100);
        // As landing then writing would leave it: the write's bytes, the
        // download's elsewhere, and nothing left GPU-modified.
        assert_eq!(guest_range(&guest, READ_BASE, 0x10), vec![0xAB; 0x10]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x10, 4), vec![0x5E; 4]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x14, 0xEC), vec![0xAB; 0xEC]);
        assert!(!cache.is_region_gpu_modified(READ_BASE, 0x100));
    }

    #[test]
    fn adjacent_gpu_side_writes_supersede_a_read_download_as_one_range() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        cache.download_memory_for_read(READ_BASE, 0x100);
        // A run of constant buffer words, then one elsewhere: two recorded writes.
        for word in 0..8u64 {
            cache.supersede_read_downloads(READ_BASE + 0x20 + word * 4, 4);
        }
        cache.supersede_read_downloads(READ_BASE + 0x80, 4);
        assert_eq!(
            *cache.superseding_writes.lock().unwrap(),
            vec![(READ_BASE + 0x20, 0x20, 1), (READ_BASE + 0x80, 4, 1)]
        );
        guest.lock()[(READ_BASE + 0x20) as usize..(READ_BASE + 0x40) as usize].fill(0x5E);
        guest.lock()[(READ_BASE + 0x80) as usize..(READ_BASE + 0x84) as usize].fill(0x5F);

        finish(&mut cache, READ_BASE, 0x100);
        assert_eq!(guest_range(&guest, READ_BASE, 0x20), vec![0xAB; 0x20]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x20, 0x20), vec![0x5E; 0x20]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x40, 0x40), vec![0xAB; 0x40]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x80, 4), vec![0x5F; 4]);
        assert_eq!(guest_range(&guest, READ_BASE + 0x84, 0x7C), vec![0xAB; 0x7C]);
        assert!(!cache.is_region_gpu_modified(READ_BASE, 0x100));
    }

    /// A Switch 2 (native tiling, read traps) cache over READ_BASE, three
    /// pages; guest memory holds `guest_byte`. Runs `body` in a child process,
    /// as the other read-trap tests do (the policy reads process settings).
    fn native_read_test(
        test_name: &str,
        body: impl FnOnce(&mut ReadCache, &Arc<parking_lot::Mutex<Vec<u8>>>, BufferId),
    ) {
        const CHILD: &str = "RUZU_TEST_NATIVE_READ_BACK";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test_name])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let tracker = DummyTracker;
        let mut cache = ReadCache::new(&tracker, TestBufferCacheRuntime::default());
        let guest = Arc::new(parking_lot::Mutex::new(vec![0x11u8; 0x4_0000]));
        cache.set_gpu_memory(Box::new(NativeGpuMemory));
        cache.set_device_memory(Box::new(TrappedMemory {
            memory: SharedDeviceMemory { bytes: Arc::clone(&guest) },
            traps: Arc::new(std::sync::Mutex::new(Vec::new())),
        }));
        let buffer_id = cache.create_buffer(READ_BASE, 0x3000, false);
        cache.memory_tracker.unmark_region_as_cpu_modified(READ_BASE, 0x3000);
        body(&mut cache, &guest, buffer_id);
    }

    /// The GPU writes `byte` over `[address, address + size)` of the buffer.
    fn native_gpu_write(cache: &mut ReadCache, buffer_id: BufferId, address: u64, size: u64, byte: u8) {
        set_buffer_bytes(cache, buffer_id, address, &vec![byte; size as usize]);
        cache.mark_written_buffer(buffer_id, address, size as u32, false);
    }

    /// What `Gpu::on_cpu_read` does for a read of `[address, address + 4)`:
    /// returns whether it needed a download.
    fn native_read(cache: &mut ReadCache, address: u64) -> bool {
        let area = cache.get_flush_area(address, 4).unwrap();
        if area.preemtive {
            return false;
        }
        let size = area.end_address - area.start_address;
        if !area.in_flight {
            cache.download_memory_for_read(area.start_address, size);
        }
        finish(cache, area.start_address, size);
        true
    }

    #[test]
    fn a_read_downloads_the_ranges_read_before_with_its_own() {
        native_read_test(
            "buffer_cache::buffer_cache::tests::a_read_downloads_the_ranges_read_before_with_its_own",
            |cache, guest, buffer_id| {
                let (page0, page2) = (READ_BASE, READ_BASE + 0x2000);
                native_gpu_write(cache, buffer_id, page0, 0x100, 0xA0);
                native_gpu_write(cache, buffer_id, page2, 0x100, 0xA2);
                assert!(native_read(cache, page0));
                assert!(native_read(cache, page2));
                // The next GPU writes of both: one read downloads both pages.
                native_gpu_write(cache, buffer_id, page0, 0x100, 0xB0);
                native_gpu_write(cache, buffer_id, page2, 0x100, 0xB2);
                let submits = cache.runtime.host_read_submits.len();
                assert!(native_read(cache, page2));
                assert_eq!(cache.runtime.host_read_submits.len(), submits + 1);
                assert!(!native_read(cache, page0), "page 0 came with page 2's download");
                assert_eq!(guest_range(guest, page0, 0x100), vec![0xB0; 0x100]);
                assert_eq!(guest_range(guest, page2, 0x100), vec![0xB2; 0x100]);
            },
        );
    }

    #[test]
    fn a_page_read_after_each_write_gets_its_download_behind_the_next_write() {
        native_read_test(
            "buffer_cache::buffer_cache::tests::a_page_read_after_each_write_gets_its_download_behind_the_next_write",
            |cache, guest, buffer_id| {
                let page = READ_BASE + 0x1000;
                // Two writes in a row read back teach the page.
                for byte in [0xC0, 0xC1] {
                    native_gpu_write(cache, buffer_id, page, 0x40, byte);
                    assert!(native_read(cache, page));
                }
                assert!(cache.runtime.host_read_queues.is_empty());
                // The next write's download is recorded right behind its
                // dispatch, before any read asks for it.
                native_gpu_write(cache, buffer_id, page, 0x40, 0xC2);
                cache.note_work_recorded(true);
                assert_eq!(cache.runtime.host_read_queues.len(), 1);
                let early_tick = cache.runtime.host_read_queues[0];
                // A read before the host GPU ran it waits for that copy alone.
                let area = cache.get_flush_area(page, 4).unwrap();
                assert!(area.in_flight && !area.preemtive);
                // Once the host GPU ran it, the read finds it in guest memory.
                cache.runtime.completed_tick = early_tick;
                cache.note_work_recorded(true);
                assert!(cache.read_downloads.is_empty());
                assert!(!native_read(cache, page));
                assert_eq!(guest_range(guest, page, 0x40), vec![0xC2; 0x40]);
                assert!(cache.runtime.host_read_waits.lock().iter().all(|&tick| tick != early_tick));
            },
        );
    }

    #[test]
    fn a_page_no_longer_read_stops_getting_early_downloads() {
        native_read_test(
            "buffer_cache::buffer_cache::tests::a_page_no_longer_read_stops_getting_early_downloads",
            |cache, _guest, buffer_id| {
                let page = READ_BASE;
                for byte in [0xD0, 0xD1] {
                    native_gpu_write(cache, buffer_id, page, 0x40, byte);
                    assert!(native_read(cache, page));
                }
                // Four writes in a row without a read, then one more: no
                // early download for the fifth.
                for byte in [0xD2, 0xD3, 0xD4, 0xD5] {
                    native_gpu_write(cache, buffer_id, page, 0x40, byte);
                    cache.note_work_recorded(true);
                    cache.runtime.completed_tick = cache.runtime.current_tick;
                    cache.note_work_recorded(true);
                }
                let queued = cache.runtime.host_read_queues.len();
                native_gpu_write(cache, buffer_id, page, 0x40, 0xD6);
                cache.note_work_recorded(true);
                assert_eq!(cache.runtime.host_read_queues.len(), queued);
            },
        );
    }

    #[test]
    fn a_kept_report_rewritten_by_a_later_gpu_write_stays_gpu_modified() {
        native_read_test(
            "buffer_cache::buffer_cache::tests::a_kept_report_rewritten_by_a_later_gpu_write_stays_gpu_modified",
            |cache, _guest, buffer_id| {
                let page = READ_BASE;
                for byte in [0xE0, 0xE1] {
                    native_gpu_write(cache, buffer_id, page, 0x40, byte);
                    assert!(native_read(cache, page));
                }
                // A report on the page, then a dispatch over its words whose
                // early download lands before the report is written.
                assert!(cache.note_report_pending(page + 0x10, 4));
                native_gpu_write(cache, buffer_id, page, 0x40, 0xE2);
                cache.note_work_recorded(true);
                cache.runtime.completed_tick = cache.runtime.current_tick;
                cache.note_work_recorded(true);
                assert!(cache.read_downloads.is_empty());
                // The report's words stay GPU-modified: its older result lands
                // over them later, and the next read downloads them again.
                assert!(cache.is_region_gpu_modified(page + 0x10, 4));
                assert!(!cache.is_region_gpu_modified(page, 0x10));
                cache.finish_report(page + 0x10, 4);
                assert!(cache.pending_reports.is_empty());
                // A report on a page no read-back learned is not kept.
                assert!(!cache.note_report_pending(READ_BASE + 0x2000, 4));
            },
        );
    }

    #[test]
    fn a_fence_pop_lands_completed_read_downloads_first() {
        let tracker = DummyTracker;
        let (mut cache, guest, _) = read_cache(&tracker, 0xAB, 0x11);
        cache.download_memory_for_read(READ_BASE, 0x100);
        cache.runtime.completed_tick = 1;
        cache.pop_async_buffers();
        assert!(cache.read_downloads.is_empty());
        assert_eq!(guest_range(&guest, READ_BASE, 0x100), vec![0xAB; 0x100]);
    }
}

