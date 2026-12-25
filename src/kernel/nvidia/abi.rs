//! The slice of the NVIDIA driver's user ABI the proxy speaks: ioctl numbers,
//! the layouts of their argument structs (offsets only — the proxy copies
//! arguments as bytes and patches the few fields it translates), and the
//! allowlists of what it passes on.
//!
//! Sources, all of NVIDIA's open-gpu-kernel-modules (MIT-licensed headers),
//! tag 595.99.02:
//! - `src/nvidia/arch/nvalloc/unix/include/nv_escape.h`,
//!   `kernel-open/common/inc/nv-ioctl-numbers.h`: the escape numbers;
//! - `src/common/sdk/nvidia/inc/nvos.h`, `kernel-open/common/inc/nv-ioctl.h`,
//!   `src/nvidia/arch/nvalloc/unix/include/nv-unix-nvos-params-wrappers.h`:
//!   the parameter structs (sizes and offsets below were checked with
//!   `offsetof`/`sizeof` against these headers on x86-64);
//! - `src/nvidia/src/kernel/rmapi/resource_list.h` and the class headers
//!   under `src/common/sdk/nvidia/inc/class`: the allocation parameter size
//!   of each class (the driver copies that many bytes whatever the caller
//!   says, see `alloc_free.c:serverAllocApiCopyIn`);
//! - `src/common/sdk/nvidia/inc/ctrl`: the control command numbers;
//!   `src/nvidia/src/kernel/rmapi/embedded_param_copy.c` lists the commands
//!   whose parameters carry pointers, none of which is in [`CONTROLS`];
//! - `kernel-open/nvidia-uvm/uvm_ioctl.h`, `uvm_linux_ioctl.h`: UVM.
//!
//! Which commands and classes CUDA, NVENC/NVDEC and `nvidia-smi` need follows
//! gVisor's nvproxy (`pkg/sentry/devices/nvproxy/version.go`, Apache-2.0),
//! whose list of pointer-free control commands this one starts from (less
//! the profiling, debugger and fabric ones), and what those programs were
//! seen to use.

/// `'F'`: the type byte of every frontend (`/dev/nvidiactl`, `/dev/nvidiaN`)
/// ioctl.
pub const NV_IOCTL_MAGIC: u32 = b'F' as u32;

// Escapes (the `_IOC_NR` of a frontend ioctl).
pub const NV_ESC_RM_ALLOC_MEMORY: u32 = 0x27;
pub const NV_ESC_RM_FREE: u32 = 0x29;
pub const NV_ESC_RM_CONTROL: u32 = 0x2a;
pub const NV_ESC_RM_ALLOC: u32 = 0x2b;
pub const NV_ESC_RM_DUP_OBJECT: u32 = 0x34;
pub const NV_ESC_RM_SHARE: u32 = 0x35;
pub const NV_ESC_RM_MAP_MEMORY: u32 = 0x4e;
pub const NV_ESC_RM_UNMAP_MEMORY: u32 = 0x4f;
pub const NV_ESC_RM_GET_EVENT_DATA: u32 = 0x52;
pub const NV_ESC_RM_ALLOC_CONTEXT_DMA2: u32 = 0x54;
pub const NV_ESC_RM_MAP_MEMORY_DMA: u32 = 0x57;
pub const NV_ESC_RM_UNMAP_MEMORY_DMA: u32 = 0x58;
pub const NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO: u32 = 0x5e;
pub const NV_ESC_CARD_INFO: u32 = 200;
pub const NV_ESC_REGISTER_FD: u32 = 201;
pub const NV_ESC_ALLOC_OS_EVENT: u32 = 206;
pub const NV_ESC_FREE_OS_EVENT: u32 = 207;
pub const NV_ESC_STATUS_CODE: u32 = 209;
pub const NV_ESC_CHECK_VERSION_STR: u32 = 210;
pub const NV_ESC_IOCTL_XFER_CMD: u32 = 211;
pub const NV_ESC_ATTACH_GPUS_TO_FD: u32 = 212;
pub const NV_ESC_QUERY_DEVICE_INTR: u32 = 213;
pub const NV_ESC_SYS_PARAMS: u32 = 214;
pub const NV_ESC_NUMA_INFO: u32 = 215;
pub const NV_ESC_WAIT_OPEN_COMPLETE: u32 = 218;

/// The escapes whose argument is a fixed struct with no pointer or
/// descriptor in it: `(escape, size)`. Passed through as bytes.
pub const SIMPLE_ESCAPES: &[(u32, usize)] = &[
    (NV_ESC_RM_FREE, 16),                       // NVOS00_PARAMETERS
    (NV_ESC_RM_DUP_OBJECT, 28),                 // NVOS55_PARAMETERS
    (NV_ESC_RM_SHARE, 24),                      // NVOS57_PARAMETERS
    (NV_ESC_RM_UNMAP_MEMORY, 32),               // NVOS34_PARAMETERS
    (NV_ESC_RM_ALLOC_CONTEXT_DMA2, 56),         // NVOS39_PARAMETERS
    (NV_ESC_RM_MAP_MEMORY_DMA, 64),             // NVOS46_PARAMETERS
    (NV_ESC_RM_UNMAP_MEMORY_DMA, 48),           // NVOS47_PARAMETERS
    (NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO, 40), // NVOS56_PARAMETERS (CPU addresses: keys only)
    (NV_ESC_STATUS_CODE, 12),                   // nv_ioctl_status_code_t
    (NV_ESC_CHECK_VERSION_STR, 72),             // nv_ioctl_rm_api_version_t
    (NV_ESC_QUERY_DEVICE_INTR, 8),              // nv_ioctl_query_device_intr_t
    (NV_ESC_SYS_PARAMS, 8),                     // nv_ioctl_sys_params_t
    (NV_ESC_WAIT_OPEN_COMPLETE, 8),             // nv_ioctl_wait_open_complete_t
];

/// `nv_ioctl_card_info_t`: `NV_ESC_CARD_INFO` takes an array of them.
pub const CARD_INFO_SIZE: usize = 72;

/// `nv_ioctl_xfer_t`: `{cmd: u32, size: u32, ptr: NvP64}`.
pub const XFER_SIZE: usize = 16;
pub const XFER_PTR: usize = 8;

/// `nv_ioctl_register_fd_t`: `{ctl_fd: int}`.
pub const REGISTER_FD_SIZE: usize = 4;

/// `nv_ioctl_alloc_os_event_t` / `nv_ioctl_free_os_event_t`:
/// `{hClient, hDevice, fd, Status}`.
pub const OS_EVENT_SIZE: usize = 16;
pub const OS_EVENT_FD: usize = 8;

/// `NVOS54_PARAMETERS` (`NV_ESC_RM_CONTROL`).
pub const NVOS54_SIZE: usize = 32;
pub const NVOS54_CMD: usize = 8;
pub const NVOS54_PARAMS: usize = 16;
pub const NVOS54_PARAMS_SIZE: usize = 24;
pub const NVOS54_STATUS: usize = 28;

/// `NVOS21_PARAMETERS` and `NVOS64_PARAMETERS` (`NV_ESC_RM_ALLOC`; the
/// latter adds `pRightsRequested`).
pub const NVOS21_SIZE: usize = 32;
pub const NVOS64_SIZE: usize = 48;
pub const NVOS21_CLASS: usize = 12;
pub const NVOS21_ALLOC_PARAMS: usize = 16;
pub const NVOS21_STATUS: usize = 28;
pub const NVOS64_RIGHTS: usize = 24;
pub const NVOS64_STATUS: usize = 40;
/// `RS_ACCESS_MASK`, what `pRightsRequested` points at.
pub const RS_ACCESS_MASK_SIZE: usize = 4;

/// `nv_ioctl_nvos02_parameters_with_fd` (`NV_ESC_RM_ALLOC_MEMORY`).
pub const NVOS02_FD_SIZE: usize = 56;
pub const NVOS02_CLASS: usize = 12;
pub const NVOS02_STATUS: usize = 40;
pub const NVOS02_FD: usize = 48;
/// `pMemory` (for an OS descriptor: the user address to pin) and `limit`
/// (its size less one).
pub const NVOS02_MEMORY: usize = 24;
pub const NVOS02_LIMIT: usize = 32;
/// `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`: memory of the caller's, pinned by
/// address.
pub const NV01_MEMORY_SYSTEM_OS_DESCRIPTOR: u32 = 0x71;

/// `nv_ioctl_nvos33_parameters_with_fd` (`NV_ESC_RM_MAP_MEMORY`).
pub const NVOS33_FD_SIZE: usize = 56;
pub const NVOS33_FD: usize = 48;

/// `NVOS41_PARAMETERS` (`NV_ESC_RM_GET_EVENT_DATA`): `pEvent` points at an
/// `NvUnixEvent`.
pub const NVOS41_SIZE: usize = 16;
pub const NVOS41_EVENT: usize = 0;
pub const NV_UNIX_EVENT_SIZE: usize = 16;

/// `NV0005_ALLOC_PARAMETERS` (event classes): `data` holds the descriptor of
/// an `NV01_EVENT_OS_EVENT`.
pub const NV0005_SIZE: usize = 24;
pub const NV0005_CLASS: usize = 8;
pub const NV0005_DATA: usize = 16;
/// The event classes an `NV01_EVENT` allocation may stand for (its
/// `NV0005_ALLOC_PARAMETERS.hClass`): the OS event only, the kernel
/// callback ones being the kernel's.
pub const EVENT_CLASSES: &[u32] = &[NV01_EVENT_OS_EVENT];

// Status codes (`nvstatuscodes.h`).
pub const NV_OK: u32 = 0;
pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
pub const NV_ERR_INVALID_CLASS: u32 = 0x22;
pub const NV_ERR_NOT_SUPPORTED: u32 = 0x56;
pub const NV_WARN_NOTHING_TO_DO: u32 = 0x0001_0006;

// Classes the proxy treats specially.
pub const NV01_EVENT: u32 = 0x5;
pub const NV01_EVENT_OS_EVENT: u32 = 0x79;
pub const NV01_MEMORY_SYSTEM: u32 = 0x3e;
/// `AMPERE_SMC_MONITOR_SESSION`: `NVC640_ALLOCATION_PARAMETERS.capDescriptor`
/// (at 0, a `NvU64`) is the descriptor of a capability
/// (`/dev/nvidia-caps/nvidia-cap<N>`).
pub const AMPERE_SMC_MONITOR_SESSION: u32 = 0xc640;

/// How long a buffer a control command's parameters point at is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Len {
    /// `NvU32` count at this offset of the parameters, times this size.
    Count(usize, usize),
    /// `NvU32` byte size at this offset, at most this many bytes (larger
    /// sizes are lowered to it for the driver, as it uses no more).
    Bytes(usize, usize),
    /// Not used by the driver: passed as null.
    Unused,
}

/// The buffers of a command's parameters: `(pointer offset, length)`.
pub type Buffers = &'static [(usize, Len)];

/// The control commands whose parameters point at buffers, the driver
/// copying each in or out (`embedded_param_copy.c`, or the command's own
/// code): `(command, parameter size, [(pointer offset, length)])`. Each
/// buffer is copied into a host one and the pointer replaced; a null one
/// stays null.
pub const EMBEDDED: &[(u32, usize, Buffers)] = &[
    // NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION: three strings of
    // sizeOfStrings bytes (the driver fills at most
    // NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_V2_MAX_STRING_SIZE).
    (
        0x0000_0101,
        40,
        &[
            (8, Len::Bytes(0, 256)),
            (16, Len::Bytes(0, 256)),
            (24, Len::Bytes(0, 256)),
        ],
    ),
    // NV0080_CTRL_CMD_GPU_GET_CLASSLIST: numClasses class ids (null: just
    // the count).
    (0x0080_0201, 16, &[(8, Len::Count(0, 4))]),
    // NV0000_CTRL_CMD_GPU_GET_ID_INFO: szName, which the driver ignores.
    (0x0000_0202, 40, &[(16, Len::Unused)]),
    // NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST: numChannels handles and ids.
    (
        0x0080_170d,
        24,
        &[(8, Len::Count(0, 4)), (16, Len::Count(0, 4))],
    ),
    // NV2080_CTRL_CMD_GR_GET_INFO: grInfoListSize NV2080_CTRL_GR_INFOs.
    (0x2080_1201, 32, &[(8, Len::Count(0, 8))]),
    // NV2080_CTRL_CMD_BUS_GET_INFO: busInfoListSize NV2080_CTRL_BUS_INFOs.
    (0x2080_1802, 16, &[(8, Len::Count(0, 8))]),
];

/// The buffers command `cmd`'s parameters point at, if it's one of
/// [`EMBEDDED`]: its parameter size and its buffers.
#[must_use]
pub fn embedded(cmd: u32) -> Option<(usize, Buffers)> {
    EMBEDDED
        .iter()
        .find(|&&(c, ..)| c == cmd)
        .map(|&(_, size, bufs)| (size, bufs))
}

/// The control commands passed through: each one's parameters are a plain
/// struct with no pointer or descriptor in it, so they're copied as bytes,
/// `paramsSize` of them. Checked against 595.99.02's sources: none is among
/// the commands whose parameters the driver follows pointers in
/// (`embedded_param_copy.c`); every one is in the driver's exported-method
/// tables (`src/nvidia/generated/g_*_nvoc.c`) as `RMCTRL_FLAGS_NON_PRIVILEGED`
/// (none `INTERNAL`), with a parameter struct of the SDK headers holding no
/// `NvP64`, pointer or descriptor (their DWARF walked, nested structs and
/// unions too). The driver itself refuses a `paramsSize` other than its
/// table's (`resControlLookup`), so the proxy doesn't repeat the sizes,
/// which differ from one driver version to the next. The commands the
/// headers don't describe are [`SIZED_CONTROLS`].
pub const CONTROLS: &[u32] = &[
    0x0000_0102, // NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO
    0x0000_012b, // NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2
    0x0000_0136, // NV0000_CTRL_CMD_SYSTEM_GET_FABRIC_STATUS
    0x0000_013a, // NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_MATRIX
    0x0000_013e, // NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2
    0x0000_01f0, // NV0000_CTRL_CMD_SYSTEM_GET_FEATURES
    0x0000_0201, // NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS
    0x0000_0204, // NV0000_CTRL_CMD_GPU_GET_DEVICE_IDS
    0x0000_0205, // NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    0x0000_0214, // NV0000_CTRL_CMD_GPU_GET_PROBED_IDS
    0x0000_0215, // NV0000_CTRL_CMD_GPU_ATTACH_IDS
    0x0000_0216, // NV0000_CTRL_CMD_GPU_DETACH_IDS
    0x0000_021b, // NV0000_CTRL_CMD_GPU_GET_PCI_INFO
    0x0000_0274, // NV0000_CTRL_CMD_GPU_GET_UUID_INFO
    0x0000_0275, // NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID
    0x0000_0279, // NV0000_CTRL_CMD_GPU_QUERY_DRAIN_STATE
    0x0000_0288, // NV0000_CTRL_CMD_GPU_GET_ACTIVE_DEVICE_IDS
    0x0000_0289, // NV0000_CTRL_CMD_GPU_ASYNC_ATTACH_ID
    0x0000_0290, // NV0000_CTRL_CMD_GPU_WAIT_ATTACH_ID
    0x0000_027b, // NV0000_CTRL_CMD_GPU_GET_MEMOP_ENABLE
    0x0000_0301, // NV0000_CTRL_CMD_GSYNC_GET_ATTACHED_IDS
    0x0000_0501, // NV0000_CTRL_CMD_EVENT_SET_NOTIFICATION
    0x0000_0603, // NV0000_CTRL_CMD_NVD_GET_TIMESTAMP
    0x0000_0a04, // NV0000_CTRL_CMD_SYNC_GPU_BOOST_GROUP_INFO
    0x0000_0b02, // NV0000_CTRL_CMD_GPUACCT_GET_ACCOUNTING_STATE
    0x0000_0d01, // NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE
    0x0000_0d04, // NV0000_CTRL_CMD_CLIENT_SET_INHERITED_SHARE_POLICY
    0x0041_0118, // NV0041_CTRL_CMD_GET_MEM_PAGE_SIZE
    0x0080_0280, // NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES
    0x0080_0288, // NV0080_CTRL_CMD_GPU_QUERY_SW_STATE_PERSISTENCE
    0x0080_0289, // NV0080_CTRL_CMD_GPU_GET_VIRTUALIZATION_MODE
    0x0080_028e, // NV0080_CTRL_CMD_GPU_GET_VGX_CAPS
    0x0080_0292, // NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2
    0x0080_0294, // NV0080_CTRL_CMD_GPU_GET_BRAND_CAPS
    0x0080_1108, // NV0080_CTRL_CMD_GR_SET_TPC_PARTITION_MODE
    0x0080_1109, // NV0080_CTRL_CMD_GR_GET_CAPS_V2
    0x0080_1307, // NV0080_CTRL_CMD_FB_GET_CAPS_V2
    0x0080_1402, // NV0080_CTRL_CMD_HOST_GET_CAPS_V2
    0x0080_1707, // NV0080_CTRL_CMD_FIFO_GET_ENGINE_CONTEXT_PROPERTIES
    0x0080_1713, // NV0080_CTRL_CMD_FIFO_GET_CAPS_V2
    0x0080_1806, // NV0080_CTRL_CMD_DMA_ADV_SCHED_GET_VA_CAPS
    0x0080_180d, // NV0080_CTRL_CMD_DMA_GET_CAPS
    0x0080_1c02, // NV0080_CTRL_CMD_BSP_GET_CAPS_V2
    0x0080_1f02, // NV0080_CTRL_CMD_NVJPG_GET_CAPS_V2
    0x0090_0107, // NV0090_CTRL_CMD_PROGRAM_VIDMEM_PROMOTE
    0x0080_1909, // NV0080_CTRL_CMD_PERF_CUDA_LIMIT_SET_CONTROL
    0x0073_0102, // NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS
    0x0073_010c, // NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE
    0x00da_0002, // NV_SEMAPHORE_SURFACE_CTRL_CMD_BIND_CHANNEL
    0x00de_0001, // NV00DE_CTRL_CMD_REQUEST_DATA_POLL
    0x2080_0102, // NV2080_CTRL_CMD_GPU_GET_INFO_V2
    0x2080_0110, // NV2080_CTRL_CMD_GPU_GET_NAME_STRING
    0x2080_0111, // NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING
    0x2080_0119, // NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO
    0x2080_012f, // NV2080_CTRL_CMD_GPU_QUERY_ECC_STATUS
    0x2080_0131, // NV2080_CTRL_CMD_GPU_QUERY_COMPUTE_MODE_RULES
    0x2080_0133, // NV2080_CTRL_CMD_GPU_QUERY_ECC_CONFIGURATION
    0x2080_013f, // NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO
    0x2080_0142, // NV2080_CTRL_CMD_GPU_GET_ID
    0x2080_0147, // NV2080_CTRL_CMD_GPU_GET_ENGINE_PARTNERLIST
    0x2080_014a, // NV2080_CTRL_CMD_GPU_GET_GID_INFO
    0x2080_014b, // NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION
    0x2080_0156, // NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION
    0x2080_0157, // NV2080_CTRL_CMD_GPU_QUERY_INFOROM_ECC_SUPPORT
    0x2080_0168, // NV2080_CTRL_CMD_GPU_GET_PES_INFO
    0x2080_016c, // NV2080_CTRL_CMD_GPU_GET_ENCODER_CAPACITY
    0x2080_0170, // NV2080_CTRL_CMD_GPU_GET_ENGINES_V2
    0x2080_0175, // NV2080_CTRL_CMD_GPU_GET_PARTITIONS
    0x2080_0181, // NV2080_CTRL_CMD_GPU_GET_PARTITION_CAPACITY
    0x2080_0185, // NV2080_CTRL_CMD_GPU_DESCRIBE_PARTITIONS
    0x2080_018b, // NV2080_CTRL_CMD_GPU_GET_ACTIVE_PARTITION_IDS
    0x2080_0195, // NV2080_CTRL_CMD_GPU_GET_COMPUTE_POLICY_CONFIG
    0x2080_01a3, // NV2080_CTRL_CMD_GET_GPU_FABRIC_PROBE_INFO
    0x2080_01a4, // NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS
    0x2080_01ab, // NV2080_CTRL_CMD_GPU_GET_RESET_STATUS
    0x2080_019f, // NV2080_CTRL_CMD_GPU_GET_SKYLINE_INFO
    0x2080_01ae, // NV2080_CTRL_CMD_GPU_GET_DRAIN_AND_RESET_STATUS
    0x2080_0301, // NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION
    0x2080_0403, // NV2080_CTRL_CMD_TIMER_GET_TIME
    0x2080_0406, // NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO
    0x2080_0407, // NV2080_CTRL_CMD_TIMER_SET_GR_TICK_FREQ
    0x2080_1206, // NV2080_CTRL_CMD_GR_GET_ZCULL_INFO
    0x2080_1208, // NV2080_CTRL_CMD_GR_CTXSW_ZCULL_BIND
    0x2080_1210, // NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE
    0x2080_1218, // NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE
    0x2080_121b, // NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER
    0x2080_1227, // NV2080_CTRL_CMD_GR_GET_CAPS_V2
    0x2080_1228, // NV2080_CTRL_CMD_GR_GET_INFO_V2
    0x2080_122a, // NV2080_CTRL_CMD_GR_GET_GPC_MASK
    0x2080_122b, // NV2080_CTRL_CMD_GR_GET_TPC_MASK
    0x2080_1230, // NV2080_CTRL_CMD_GR_GET_SM_ISSUE_RATE_MODIFIER
    0x2080_1239, // NV2080_CTRL_CMD_GR_GET_GFX_GPC_AND_TPC_INFO
    0x2080_1303, // NV2080_CTRL_CMD_FB_GET_INFO_V2
    0x2080_1315, // NV2080_CTRL_CMD_FB_GET_GPU_CACHE_INFO
    0x2080_1320, // NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO
    0x2080_1322, // NV2080_CTRL_CMD_FB_GET_OFFLINED_PAGES
    0x2080_1344, // NV2080_CTRL_CMD_FB_GET_REMAPPED_ROWS
    0x2080_1347, // NV2080_CTRL_CMD_FB_GET_ROW_REMAPPER_HISTOGRAM
    0x2080_1352, // NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_LAYOUT
    0x2080_1357, // NV2080_CTRL_CMD_FB_QUERY_DRAM_ENCRYPTION_INFOROM_SUPPORT
    0x2080_1701, // NV2080_CTRL_CMD_MC_GET_ARCH_INFO
    0x2080_1702, // NV2080_CTRL_CMD_MC_SERVICE_INTERRUPTS
    0x2080_1801, // NV2080_CTRL_CMD_BUS_GET_PCI_INFO
    0x2080_1803, // NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO
    0x2080_1813, // NV2080_CTRL_CMD_BUS_GET_PEX_COUNTERS
    0x2080_1816, // NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS
    0x2080_1819, // NV2080_CTRL_CMD_BUS_GET_PEX_UTIL_COUNTERS
    0x2080_1823, // NV2080_CTRL_CMD_BUS_GET_INFO_V2
    0x2080_1829, // NV2080_CTRL_CMD_BUS_GET_PCIE_REQ_ATOMICS_CAPS
    0x2080_182a, // NV2080_CTRL_CMD_BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS
    0x2080_182b, // NV2080_CTRL_CMD_BUS_GET_C2C_INFO
    0x2080_200a, // NV2080_CTRL_CMD_PERF_BOOST
    0x2080_2096, // NV2080_CTRL_CMD_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2
    0x2080_2209, // NV2080_CTRL_CMD_RC_GET_WATCHDOG_INFO
    0x2080_220c, // NV2080_CTRL_CMD_RC_RELEASE_WATCHDOG_REQUESTS
    0x2080_2210, // NV2080_CTRL_CMD_RC_SOFT_DISABLE_WATCHDOG
    0x2080_2a02, // NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK
    0x2080_2a03, // NV2080_CTRL_CMD_CE_GET_CAPS_V2
    0x2080_2a0a, // NV2080_CTRL_CMD_CE_GET_ALL_CAPS
    0x2080_3001, // NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS
    0x2080_3002, // NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS
    0x2080_300e, // NV2080_CTRL_CMD_NVLINK_GET_POWER_STATE
    0x2080_303f, // NV2080_CTRL_CMD_NVLINK_GET_L1_THRESHOLD
    0x2080_3125, // NV2080_CTRL_CMD_FLCN_GET_CTX_BUFFER_SIZE
    0x2080_3400, // NV2080_CTRL_CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS
    0x2080_3504, // NV2080_CTRL_CMD_FLA_GET_FABRIC_MEM_STATS
    0x2080_3601, // NV2080_CTRL_CMD_GSP_GET_FEATURES
    0x2080_3801, // NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO
    0x2080_3d07, // NV2080_CTRL_CMD_OS_UNIX_VIDMEM_PERSISTENCE_STATUS
    0x906f_0101, // NV906F_CTRL_GET_CLASS_ENGINEID
    0x906f_0102, // NV906F_CTRL_CMD_RESET_CHANNEL
    0x906f_0106, // NV906F_CTRL_CMD_GET_MMU_FAULT_INFO
    0x9096_0101, // NV9096_CTRL_CMD_SET_ZBC_COLOR_CLEAR
    0x9096_0102, // NV9096_CTRL_CMD_SET_ZBC_DEPTH_CLEAR
    0x9096_0105, // NV9096_CTRL_CMD_SET_ZBC_STENCIL_CLEAR
    0x9096_0106, // NV9096_CTRL_CMD_GET_ZBC_CLEAR_TABLE_SIZE
    0x9096_0107, // NV9096_CTRL_CMD_GET_ZBC_CLEAR_TABLE_ENTRY
    0x83de_0309, // NV83DE_CTRL_CMD_DEBUG_SET_EXCEPTION_MASK
    0x90e6_0102, // NV90E6_CTRL_CMD_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK
    0xa06c_0101, // NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    0xa06c_0103, // NVA06C_CTRL_CMD_SET_TIMESLICE
    0xa06c_0105, // NVA06C_CTRL_CMD_PREEMPT
    0xa06f_0103, // NVA06F_CTRL_CMD_GPFIFO_SCHEDULE
    0xa06f_0104, // NVA06F_CTRL_CMD_BIND
    0xa06f_0108, // NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER
    0xc36f_0108, // NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    0xc36f_010a, // NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX
    0xc56f_010b, // NVC56F_CTRL_CMD_GET_KMB
    0xcb33_0101, // NV_CONF_COMPUTE_CTRL_CMD_SYSTEM_GET_CAPABILITIES
    0xcb33_0104, // NV_CONF_COMPUTE_CTRL_CMD_SYSTEM_GET_GPUS_STATE
    0xcb33_0106, // NV_CONF_COMPUTE_CTRL_CMD_GPU_GET_VIDMEM_SIZE
    0xcb33_010b, // NV_CONF_COMPUTE_CTRL_CMD_GPU_GET_NUM_SECURE_CHANNELS
];

/// The control commands NVIDIA's published sources don't describe, passed
/// through only with exactly this `paramsSize`: `(command, size)`. CUDA,
/// NVENC/NVDEC and NVML issue them. None holds a pointer the driver follows:
///
/// * `0x2080_0145`/`0x2080_0146`: the driver's
///   `subdeviceCtrlCmdGpuAcquireComputeModeReservation` / `…Release…`
///   (gVisor's `NV2080_CTRL_CMD_GPU_ACQUIRE/RELEASE_COMPUTE_MODE_RESERVATION`),
///   parameter size 0 in its method table: no parameters.
/// * `0x0080_028b`: no method of 595.99.02's (the driver answers
///   `NV_ERR_NOT_SUPPORTED`); gVisor's `UNKNOWN_CONTROL_COMMAND_80028B`,
///   one byte.
/// * The `0x8000`-bit ones ("GSS legacy" commands, `RM_GSS_LEGACY_MASK`):
///   the open driver never decodes them — `RmGssLegacyRpcCmd` copies
///   `paramsSize` bytes flat to the GSP firmware and back
///   (`rmapi_gss_legacy_control.c`), so their layouts are the firmware's,
///   unpublished; and they reach no pointer of the caller's. Nor does the
///   driver check their size: the sizes here are what 595.99.02's
///   userspace sends (another version's, if they differ, are refused and
///   logged with `NIXVM_LOG_DENIALS=1`). gVisor passes them all, unsized.
/// * `0x2081_0108`: `NV2081_BINAPI`'s, passed as bytes to the firmware too
///   (`binapiControl_IMPL`).
pub const SIZED_CONTROLS: &[(u32, usize)] = &[
    (0x2080_0145, 0),     // compute mode reservation: acquire
    (0x2080_0146, 0),     // and release
    (0x0080_028b, 1),     // (unnamed)
    (0x2080_8159, 332),   // GPU legacy (CUDA, NVML)
    (0x2080_8162, 1),     // GPU legacy (CUDA)
    (0x2080_8163, 4),     // GPU legacy (NVENC/NVDEC)
    (0x2080_8164, 4),     // GPU legacy (NVENC/NVDEC)
    (0x2080_8165, 1),     // GPU legacy (NVENC/NVDEC)
    (0x2080_852e, 596),   // thermal legacy (NVML)
    (0x2080_852f, 844),   // thermal legacy (NVML)
    (0x2080_9001, 8),     // clock legacy (NVENC/NVDEC)
    (0x2080_9009, 8),     // clock legacy (NVML)
    (0x2080_9064, 520),   // clock legacy (NVML)
    (0x2080_a028, 2192),  // perf legacy (NVENC/NVDEC)
    (0x2080_a612, 54352), // power management legacy (NVML)
    (0x2080_a618, 8632),  // power management legacy (NVML)
    (0x2081_0108, 992),   // NV2081_BINAPI (CUDA)
];

/// `NV2080_CTRL_CMD_GPU_GET_PIDS` and `NV2080_CTRL_CMD_GPU_GET_PID_INFO`:
/// the host processes using the GPU, and their use of it. Not the guest's
/// to know: `GET_PIDS` is answered here with no process
/// (`NV2080_CTRL_GPU_GET_PIDS_PARAMS.numPids`, at [`GET_PIDS_NUM`], 0),
/// `GET_PID_INFO` refused.
pub const GPU_GET_PIDS: u32 = 0x2080_018d;
pub const GPU_GET_PID_INFO: u32 = 0x2080_018e;
pub const GET_PIDS_NUM: usize = 8;

/// The most bytes of control parameters copied
/// (`RMAPI_PARAM_COPY_MAX_PARAMS_SIZE` is 1 MiB).
pub const MAX_CONTROL_PARAMS: usize = 1 << 20;

/// The classes `NV_ESC_RM_ALLOC` may allocate: `(class, alloc params
/// size)`, the size the driver copies (`resource_list.h`). None of their
/// parameter structs holds a pointer the driver follows; the one with a
/// descriptor ([`NV01_EVENT_OS_EVENT`]) is translated.
pub const CLASSES: &[(u32, usize)] = &[
    (0x0000, 4),   // NV01_ROOT (NvHandle)
    (0x0001, 4),   // NV01_ROOT_NON_PRIV
    (0x0041, 4),   // NV01_ROOT_CLIENT
    (0x0080, 56),  // NV01_DEVICE_0 (NV0080_ALLOC_PARAMETERS)
    (0x2080, 4),   // NV20_SUBDEVICE_0 (NV2080_ALLOC_PARAMETERS)
    (0x2081, 4),   // NV2081_BINAPI
    (0x003e, 128), // NV01_MEMORY_SYSTEM (NV_MEMORY_ALLOCATION_PARAMS; address is out only)
    (0x0040, 128), // NV01_MEMORY_LOCAL_USER
    (0x50a0, 128), // NV50_MEMORY_VIRTUAL
    (0x0070, 24),  // NV01_MEMORY_VIRTUAL (NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS)
    (0x0079, 24),  // NV01_EVENT_OS_EVENT (NV0005_ALLOC_PARAMETERS; data: a descriptor)
    (0x9067, 12),  // FERMI_CONTEXT_SHARE_A (NV_CTXSHARE_ALLOCATION_PARAMETERS)
    (0x90f1, 56),  // FERMI_VASPACE_A (NV_VASPACE_ALLOCATION_PARAMETERS)
    (0xa06c, 20),  // KEPLER_CHANNEL_GROUP_A (NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS)
    (0x900e, 0),   // MPS_COMPUTE
    (0x90e6, 0),   // GF100_SUBDEVICE_MASTER
    (0x90e7, 0),   // GF100_SUBDEVICE_INFOROM
    (0x9096, 0),   // GF100_ZBC_CLEAR
    (0x9072, 12),  // GF100_DISP_SW (NV9072_ALLOCATION_PARAMETERS)
    (0x0073, 0),   // NV04_DISPLAY_COMMON (what NVML asks of displays)
    (0x0002, 32),  // NV01_CONTEXT_DMA (NV_CONTEXT_DMA_ALLOCATION_PARAMS: handles, offsets)
    (0xa0bc, 20),  // NVENC_SW_SESSION (NVA0BC_ALLOC_PARAMETERS: sizes, a handle)
    (0x83de, 12),  // GT200_DEBUGGER (NV83DE_ALLOC_PARAMETERS: handles)
    (0xc640, 8),   // AMPERE_SMC_MONITOR_SESSION (capDescriptor: a descriptor)
    (0x00da, 16),  // NV_SEMAPHORE_SURFACE
    (0x00de, 8),   // RM_USER_SHARED_DATA (NV00DE_ALLOC_PARAMETERS)
    (0xcb33, 4),   // NV_CONFIDENTIAL_COMPUTE
    // Channels (NV_CHANNEL_ALLOC_PARAMS).
    (0xc46f, 368), // TURING_CHANNEL_GPFIFO_A
    (0xc56f, 368), // AMPERE_CHANNEL_GPFIFO_A
    (0xc86f, 368), // HOPPER_CHANNEL_GPFIFO_A
    (0xc96f, 368), // BLACKWELL_CHANNEL_GPFIFO_A
    (0xca6f, 368), // BLACKWELL_CHANNEL_GPFIFO_B
    // Engines on a channel (NV_GR_ALLOCATION_PARAMETERS).
    (0x902d, 16), // FERMI_TWOD_A
    (0xa140, 16), // KEPLER_INLINE_TO_MEMORY_B
    (0xcd40, 16), // BLACKWELL_INLINE_TO_MEMORY_A
    (0xc597, 16), // TURING_A
    (0xc5c0, 16), // TURING_COMPUTE_A
    (0xc697, 16), // AMPERE_A
    (0xc6c0, 16), // AMPERE_COMPUTE_A
    (0xc797, 16), // AMPERE_B
    (0xc7c0, 16), // AMPERE_COMPUTE_B
    (0xc997, 16), // ADA_A
    (0xc9c0, 16), // ADA_COMPUTE_A
    (0xcb97, 16), // HOPPER_A
    (0xcbc0, 16), // HOPPER_COMPUTE_A
    (0xcd97, 16), // BLACKWELL_A
    (0xcdc0, 16), // BLACKWELL_COMPUTE_A
    (0xce97, 16), // BLACKWELL_B
    (0xcec0, 16), // BLACKWELL_COMPUTE_B
    // Copy engines (NVB0B5_ALLOCATION_PARAMETERS).
    (0xc5b5, 8), // TURING_DMA_COPY_A
    (0xc6b5, 8), // AMPERE_DMA_COPY_A
    (0xc7b5, 8), // AMPERE_DMA_COPY_B
    (0xc8b5, 8), // HOPPER_DMA_COPY_A
    (0xc9b5, 8), // BLACKWELL_DMA_COPY_A
    (0xcab5, 8), // BLACKWELL_DMA_COPY_B
    // Doorbells.
    (0xc361, 0), // VOLTA_USERMODE_A
    (0xc461, 0), // TURING_USERMODE_A
    (0xc561, 0), // AMPERE_USERMODE_A
    (0xc661, 2), // HOPPER_USERMODE_A (NV_HOPPER_USERMODE_A_PARAMS)
    (0xc761, 2), // BLACKWELL_USERMODE_A
    // Video: NVDEC (NV_BSP_), NVENC (NV_MSENC_), NVJPG and OFA allocation
    // parameters, 12 bytes each.
    (0xb8b0, 12), // NVB8B0_VIDEO_DECODER
    (0xc4b0, 12), // NVC4B0_VIDEO_DECODER
    (0xc6b0, 12), // NVC6B0_VIDEO_DECODER
    (0xc7b0, 12), // NVC7B0_VIDEO_DECODER
    (0xc9b0, 12), // NVC9B0_VIDEO_DECODER
    (0xcdb0, 12), // NVCDB0_VIDEO_DECODER
    (0xceb0, 12), // NVCEB0_VIDEO_DECODER
    (0xcfb0, 12), // NVCFB0_VIDEO_DECODER
    (0xd1b0, 12), // NVD1B0_VIDEO_DECODER
    (0xc4b7, 12), // NVC4B7_VIDEO_ENCODER
    (0xc7b7, 12), // NVC7B7_VIDEO_ENCODER
    (0xc9b7, 12), // NVC9B7_VIDEO_ENCODER
    (0xceb7, 12), // NVCEB7_VIDEO_ENCODER
    (0xcfb7, 12), // NVCFB7_VIDEO_ENCODER
    (0xd1b7, 12), // NVD1B7_VIDEO_ENCODER
    (0xb8d1, 12), // NVB8D1_VIDEO_NVJPG
    (0xc4d1, 12), // NVC4D1_VIDEO_NVJPG
    (0xc9d1, 12), // NVC9D1_VIDEO_NVJPG
    (0xcdd1, 12), // NVCDD1_VIDEO_NVJPG
    (0xced0, 12), // NVCED0_VIDEO_NVJPG
    (0xcfd1, 12), // NVCFD1_VIDEO_NVJPG
    (0xb8fa, 12), // NVB8FA_VIDEO_OFA
    (0xc6fa, 12), // NVC6FA_VIDEO_OFA
    (0xc7fa, 12), // NVC7FA_VIDEO_OFA
    (0xc9fa, 12), // NVC9FA_VIDEO_OFA
    (0xcdfa, 12), // NVCDFA_VIDEO_OFA
    (0xcefa, 12), // NVCEFA_VIDEO_OFA
    (0xcffa, 12), // NVCFFA_VIDEO_OFA
    (0xd1fa, 12), // NVD1FA_VIDEO_OFA
];

/// The allocation parameter size of `class`, if it may be allocated.
#[must_use]
pub fn class_params(class: u32) -> Option<usize> {
    CLASSES.iter().find(|&&(c, _)| c == class).map(|&(_, s)| s)
}

/// Whether control command `cmd` is passed through with `paramsSize`
/// `len`.
#[must_use]
pub fn control_allowed(cmd: u32, len: usize) -> bool {
    CONTROLS.contains(&cmd) || SIZED_CONTROLS.contains(&(cmd, len))
}

// UVM (`/dev/nvidia-uvm`): its ioctl numbers are the bare command, with no
// size in them; each takes a fixed struct, ending in (or holding) an
// `NV_STATUS rmStatus`.
pub const UVM_INITIALIZE: u32 = 0x3000_0001;
pub const UVM_DEINITIALIZE: u32 = 0x3000_0002;
pub const UVM_MM_INITIALIZE: u32 = 75;
/// `UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE`: the VA space isn't tied to
/// the opening process's memory (no HMM, no ATS, no pageable memory access):
/// nixvm's own address space is never the GPU's to reach.
pub const UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE: u64 = 0x2;

/// What a UVM struct holds that isn't plain data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvmFd {
    /// Nothing.
    None,
    /// A frontend descriptor (`rmCtrlFd`) at this offset.
    Frontend(usize),
    /// A UVM descriptor (`uvmFd`) at this offset.
    Uvm(usize),
}

/// The UVM ioctls passed through: `(command, size, status offset, fd)`.
/// None holds a pointer; the addresses in them are GPU virtual addresses of
/// the VA space (in sharing mode, never this process's memory).
pub const UVM_IOCTLS: &[(u32, usize, usize, UvmFd)] = &[
    (UVM_INITIALIZE, 16, 8, UvmFd::None),
    (23, 16, 8, UvmFd::None),                 // UVM_CREATE_RANGE_GROUP
    (24, 16, 8, UvmFd::None),                 // UVM_DESTROY_RANGE_GROUP
    (25, 32, 28, UvmFd::Frontend(16)),        // UVM_REGISTER_GPU_VASPACE
    (26, 20, 16, UvmFd::None),                // UVM_UNREGISTER_GPU_VASPACE
    (27, 56, 48, UvmFd::Frontend(16)),        // UVM_REGISTER_CHANNEL
    (28, 12, 8, UvmFd::None),                 // UVM_UNREGISTER_CHANNEL
    (29, 36, 32, UvmFd::None),                // UVM_ENABLE_PEER_ACCESS
    (30, 36, 32, UvmFd::None),                // UVM_DISABLE_PEER_ACCESS
    (31, 32, 24, UvmFd::None),                // UVM_SET_RANGE_GROUP
    (33, 9264, 9260, UvmFd::Frontend(9248)),  // UVM_MAP_EXTERNAL_ALLOCATION
    (34, 16, 8, UvmFd::None),                 // UVM_FREE
    (37, 40, 36, UvmFd::Frontend(24)),        // UVM_REGISTER_GPU
    (38, 20, 16, UvmFd::None),                // UVM_UNREGISTER_GPU
    (39, 8, 4, UvmFd::None),                  // UVM_PAGEABLE_MEM_ACCESS
    (42, 40, 36, UvmFd::None),                // UVM_SET_PREFERRED_LOCATION
    (43, 24, 16, UvmFd::None),                // UVM_UNSET_PREFERRED_LOCATION
    (44, 24, 16, UvmFd::None),                // UVM_ENABLE_READ_DUPLICATION
    (45, 24, 16, UvmFd::None),                // UVM_DISABLE_READ_DUPLICATION
    (46, 40, 32, UvmFd::None),                // UVM_SET_ACCESSED_BY
    (47, 40, 32, UvmFd::None),                // UVM_UNSET_ACCESSED_BY
    (51, 80, 72, UvmFd::None),                // UVM_MIGRATE
    (53, 32, 24, UvmFd::None),                // UVM_MIGRATE_RANGE_GROUP
    (65, 40, 32, UvmFd::None),                // UVM_MAP_DYNAMIC_PARALLELISM_REGION
    (66, 40, 32, UvmFd::None),                // UVM_UNMAP_EXTERNAL
    (68, 9248, 9240, UvmFd::None),            // UVM_ALLOC_SEMAPHORE_POOL
    (69, 4, 0, UvmFd::None),                  // UVM_CLEAN_UP_ZOMBIE_RESOURCES
    (70, 24, 20, UvmFd::None),                // UVM_PAGEABLE_MEM_ACCESS_ON_GPU
    (72, 24, 16, UvmFd::None),                // UVM_VALIDATE_VA_RANGE
    (73, 24, 16, UvmFd::None),                // UVM_CREATE_EXTERNAL_RANGE
    (74, 40, 32, UvmFd::None),                // UVM_MAP_EXTERNAL_SPARSE
    (UVM_MM_INITIALIZE, 8, 4, UvmFd::Uvm(0)), // UVM_MM_INITIALIZE
    (80, 32, 24, UvmFd::None),                // UVM_DISCARD
];

/// The UVM ioctl `cmd`, if passed through: its size, status offset and
/// descriptor field.
#[must_use]
pub fn uvm_ioctl(cmd: u32) -> Option<(usize, usize, UvmFd)> {
    UVM_IOCTLS
        .iter()
        .find(|&&(c, ..)| c == cmd)
        .map(|&(_, size, status, fd)| (size, status, fd))
}

/// `_IOC_NR`, `_IOC_TYPE` and `_IOC_SIZE` of an ioctl request.
#[must_use]
pub fn ioc_nr(req: u32) -> u32 {
    req & 0xff
}
#[must_use]
pub fn ioc_type(req: u32) -> u32 {
    (req >> 8) & 0xff
}
#[must_use]
pub fn ioc_size(req: u32) -> usize {
    ((req >> 16) & 0x3fff) as usize
}

/// `_IOWR('F', nr, size)`: the request a frontend escape is made with.
#[must_use]
pub fn iowr(nr: u32, size: usize) -> u32 {
    (3 << 30) | ((size as u32 & 0x3fff) << 16) | (NV_IOCTL_MAGIC << 8) | (nr & 0xff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_round_trip() {
        // What strace showed CUDA issue: _IOC(_IOC_READ|_IOC_WRITE, 0x46, 0x2a, 0x20).
        let req = iowr(NV_ESC_RM_CONTROL, NVOS54_SIZE);
        assert_eq!(req, 0xc020_462a);
        assert_eq!(ioc_nr(req), NV_ESC_RM_CONTROL);
        assert_eq!(ioc_type(req), NV_IOCTL_MAGIC);
        assert_eq!(ioc_size(req), NVOS54_SIZE);
    }

    #[test]
    fn tables_are_sorted_out() {
        // No class or command listed twice (a typo would shadow another).
        let mut c: Vec<u32> = CLASSES.iter().map(|&(c, _)| c).collect();
        c.sort_unstable();
        c.dedup();
        assert_eq!(c.len(), CLASSES.len());
        let mut k = CONTROLS.to_vec();
        k.extend(SIZED_CONTROLS.iter().map(|&(c, _)| c));
        k.extend(EMBEDDED.iter().map(|&(c, ..)| c));
        k.sort_unstable();
        k.dedup();
        assert_eq!(
            k.len(),
            CONTROLS.len() + SIZED_CONTROLS.len() + EMBEDDED.len()
        );
        // A command the headers don't describe passes with its size only.
        assert!(control_allowed(0x2080_0145, 0));
        assert!(!control_allowed(0x2080_0145, 8));
        assert!(control_allowed(0x2080_a618, 8632));
        assert!(!control_allowed(0x2080_a618, 8633));
        assert!(control_allowed(0x2080_0110, 68)); // GPU_GET_NAME_STRING
        // The host's processes aren't the guest's to list.
        assert!(!CONTROLS.contains(&GPU_GET_PIDS));
        assert!(!CONTROLS.contains(&GPU_GET_PID_INFO));
        assert!(embedded(GPU_GET_PIDS).is_none() && embedded(GPU_GET_PID_INFO).is_none());
        // The event and memory classes the proxy handles are there.
        assert_eq!(class_params(NV01_EVENT_OS_EVENT), Some(24));
        // An `NV01_EVENT` is allocated as the class it names, whose
        // parameters are `NV0005_ALLOC_PARAMETERS` too.
        for &c in EVENT_CLASSES {
            assert_eq!(class_params(c), Some(NV0005_SIZE));
        }
        assert!(class_params(NV01_EVENT).is_none());
        assert_eq!(class_params(NV01_MEMORY_SYSTEM), Some(128));
        assert!(class_params(0x71).is_none(), "no OS descriptors");
        assert_eq!(uvm_ioctl(UVM_MM_INITIALIZE), Some((8, 4, UvmFd::Uvm(0))));
        assert!(uvm_ioctl(62).is_none(), "no UVM_TOOLS_READ_PROCESS_MEMORY");
    }
}
