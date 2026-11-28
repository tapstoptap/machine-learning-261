# Bàn giao T1 — Khánh

Phạm vi: T1 Tabular và MLP bonus theo `WORKFLOW.md`. Không sửa mã T2/T3
hoặc `modules/common`. Quang là reviewer T1; Phúc ghép phần báo cáo, xác nhận
metadata thành viên và tạo tag nộp bài. Chưa có trao đổi/approval thực tế từ hai
bạn; tài liệu này ghi giao diện và các điểm cần review, không thay cho xác nhận.

## Chạy

Tại thư mục gốc repo, dùng Python >=3.10, scikit-learn >=1.2:

```powershell
python -m pip install numpy pandas scikit-learn matplotlib PyYAML threadpoolctl
python -m unittest discover -s tests -v
python -m modules.tabular.experiments
```

Lệnh cuối tự tải UCI. Dùng dữ liệu đã có:

```powershell
python -m modules.tabular.experiments --data '../bank+marketing/bank-additional/bank-additional/bank-additional-full.csv'
```

`--train-size 8000` chỉ lấy mẫu train để kiểm tra nhanh; không thay test. Mặc
định không lấy mẫu. `--n-jobs 1` giới hạn chi phí CPU; đo thời gian thực tế trong
`reports/results/tabular_run.json`. Không mặc định khẳng định Colab dưới 30 phút.

Theo notebook template của nhóm: đặt `TASK = "tabular"`,
`REPO_REF = "t1/bank-marketing"` và `SUBSAMPLE = None` ở section 1.
Notebook truyền `SUBSAMPLE` vào `cfg["subsample"]`; CLI `--train-size` cũng đặt
khóa này. `data.train_size` chỉ còn là fallback cho config cũ thiếu `subsample`.
Template `_template.ipynb` được giữ nguyên và chạy kiểm tra demo local;
bằng chứng ở `reports/results/tabular_template_demo_validation.*`.

## Giao diện và đầu ra cho nhóm

- `pipeline.py`: `load_data(cfg)`, `build_pipeline(cfg)`, `extract_features(cfg, X)`.
  `model` vẫn là tên bước classifier. Export lần cuối dùng cùng một pipeline đã
  fit train để ghi cả train/test, nhãn và chỉ số dòng gốc.
- `runner.py` của T1 tái dùng `expand_grid`, `evaluate`, `save_confusion_matrix`;
  đổi cách chia fold thành `StratifiedGroupKFold` để giữ cùng vector đầu vào
  trong một fold. Giữ nguyên cột kết quả của common runner và thêm CV std.
- `tabular.csv`: 18 cấu hình; `tabular_mlp.csv`: MLP; `tabular_ablation.csv`:
  4 cấu hình chẩn đoán; `tabular_comparison.csv`: traditional tốt nhất theo CV
  so với MLP. `tabular_cv_*.csv` và các file CV tương ứng lưu mọi candidate/fold.
- `tabular_selected_config.json`, `tabular_run.json`: cấu hình được chọn và môi
  trường/thời gian chạy. `tabular_baseline.csv`: dự đoán lớp phổ biến của train.
- `reports/tabular_report.md`: phần T1 để Phúc ghép báo cáo PDF chung.
- `features/tabular/*.npy` và manifest: features, labels, source row IDs; từng
  file nhỏ hơn 50 MB. Không commit `data/` hay `outputs_tabular.zip`.

## Tạo nhánh và push

Bản skeleton tải về hiện **không có `.git`**. Quy trình dưới đây clone repo
thật sang thư mục mới, tạo nhánh rồi chép phần đã làm. Thư mục đích phải chưa
tồn tại; `git clone` sẽ dừng nếu có sẵn. Chạy PowerShell:

```powershell
$src = 'D:\261\ML\BTL\machine-learning-261-common-skeleton'
$dst = 'D:\261\ML\BTL\machine-learning-261-khanh'
# Until common/skeleton is merged, branch from it. Afterwards use 'main'.
$baseRef = 'common/skeleton'
git clone --branch $baseRef https://github.com/tapstoptap/machine-learning-261.git $dst
if ($LASTEXITCODE -ne 0) { throw 'Clone failed; stop here.' }
Set-Location $dst
git switch -c t1/bank-marketing
if ($LASTEXITCODE -ne 0) { throw 'Branch creation failed; stop here.' }

$paths = @(
  'modules/tabular/pipeline.py', 'modules/tabular/runner.py',
  'modules/tabular/eda.py', 'modules/tabular/experiments.py',
  'configs/tabular.yaml', 'notebooks/task1_tabular.ipynb',
  'tests/test_tabular.py', 'reports/tabular_report.md',
  'reports/tabular_handoff.md', 'features/tabular'
)
foreach ($relative in $paths) {
  $target = Join-Path $dst $relative
  $sourcePath = Join-Path $src $relative
  if (Test-Path -LiteralPath $sourcePath -PathType Container) {
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    Get-ChildItem -LiteralPath $sourcePath | Copy-Item -Destination $target -Recurse -Force
  } else {
    New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
    Copy-Item -LiteralPath $sourcePath -Destination $target -Force
  }
}
foreach ($folder in @('reports/results', 'reports/figures')) {
  New-Item -ItemType Directory -Force -Path (Join-Path $dst $folder) | Out-Null
  Get-ChildItem -LiteralPath (Join-Path $src $folder) -Filter 'tabular*' -File |
    Copy-Item -Destination (Join-Path $dst $folder)
}
```

Bốn file tài liệu chung `README.md`, `reports/datasets.md`,
`reports/contribution_log.md`, `features/LINKS.md` có cập nhật nhỏ cho T1 trong bản đã chuẩn bị.
So sánh với bản clone và ghép **chỉ phần T1** nếu repo đã có thay đổi mới của
nhóm. Nếu bốn file trên vẫn đúng bản skeleton ban đầu, có thể chép trực tiếp:

```powershell
foreach ($relative in @('README.md','reports/datasets.md','reports/contribution_log.md','features/LINKS.md')) {
  Copy-Item -LiteralPath (Join-Path $src $relative) -Destination (Join-Path $dst $relative) -Force
}

git status --short
git diff --stat
git add modules/tabular configs/tabular.yaml notebooks/task1_tabular.ipynb tests/test_tabular.py reports/tabular_report.md reports/tabular_handoff.md reports/results/tabular* reports/figures/tabular* features/tabular features/LINKS.md README.md reports/datasets.md reports/contribution_log.md
git diff --cached --stat
git commit -m "feat(t1): implement Bank Marketing pipeline and MLP comparison"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed; do not push yet.' }
git push -u origin t1/bank-marketing
```

Tạo PR vào nhánh chính, yêu cầu Quang review. Chỉ push khi có quyền ghi vào repo;
nếu không có, dùng fork của tài khoản Khánh làm remote push.

## Phần cần xác nhận sau push

1. Mở notebook trên Colab bằng link trong README, dùng runtime mới và Run all.
   Lưu thời gian, log, commit, tải output bundle; ghi rõ nếu dùng subsample.
2. Xác nhận keep dataset trên PR sau bước trên. Không ghi đã kiểm chứng Colab khi
   mới chỉ chạy local.
3. Quang review T1, Phúc xem adapter chia nhóm và ghép báo cáo. Khánh còn nhiệm
   vụ review T3 khi Minh có PR; hiện skeleton T3 chưa có mã để review.
4. Điền MSSV/email, giờ đóng góp thực tế; không tự suy ra % hay tạo bằng chứng họp.
5. Khi nhóm tạo `v1.0-submission`, cập nhật `REPO_REF` và link notebook sang tag
   đó rồi xác nhận Run all lần cuối. PDF báo cáo chung do Phúc ghép.
