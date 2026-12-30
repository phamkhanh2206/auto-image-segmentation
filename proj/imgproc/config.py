from dataclasses import dataclass, field, replace


@dataclass
class PreprocessParams:
    enabled: bool = True
    denoise: str = "median+bilateral"   # none, median, gaussian, bilateral, median+bilateral, nlm
    median_k: int = 3
    bilateral_sigma: float = 40.0
    fix_illum: bool = True
    illum_size: int = 0                 # cỡ phần tử cấu trúc để lấy nền, 0 = tự chọn
    clahe_clip: float = 0.0             # 0 = không dùng CLAHE
    sharpen: float = 0.0                # 0 = không làm nét


@dataclass
class GeometryParams:
    enabled: bool = True
    auto_deskew: bool = True
    manual_angle: float = 0.0           # góc chỉnh tay, cộng thêm vào góc tự tìm
    auto_perspective: bool = False
    auto_crop: bool = True
    crop_px: int = 0
    flip_h: bool = False
    flip_v: bool = False
    shift_x: int = 0
    shift_y: int = 0


@dataclass
class SegmentParams:
    enabled: bool = True
    method: str = "sauvola"             # sauvola, otsu, auto, niblack, adaptive_gauss, manual
    threshold: int = 128                # chỉ dùng khi method = manual
    window: int = 21
    k: float = 0.1
    auto_eta: float = 0.60              # method = auto: nếu eta >= số này thì dùng Otsu, không thì Sauvola
    objects: str = "auto"               # auto, bright, dark: vật sáng hay tối hơn nền
    morph_k: int = 3                    # cỡ kernel morphology, 0 = tắt
    fill_holes: bool = True


@dataclass
class ObjectParams:
    split_touching: bool = True
    h_ratio: float = 0.04               # độ sâu h so với bán kính lớn nhất của vùng
    min_area: int = 30
    max_area: int = 0                   # 0 = không giới hạn
    border_clear: bool = False
    normalize: bool = False


@dataclass
class PipelineConfig:
    pre: PreprocessParams = field(default_factory=PreprocessParams)
    geo: GeometryParams = field(default_factory=GeometryParams)
    seg: SegmentParams = field(default_factory=SegmentParams)
    obj: ObjectParams = field(default_factory=ObjectParams)

    def copy(self):
        return PipelineConfig(replace(self.pre), replace(self.geo), replace(self.seg), replace(self.obj))
