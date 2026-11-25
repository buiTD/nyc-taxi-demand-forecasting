# Quy ước commit

```text
<type>(<scope>): <summary>
```

- `type`: `feat` (chức năng), `fix` (sửa lỗi), `docs` (tài liệu), `refactor` (đổi cấu trúc), `test` (kiểm thử), `chore` (bảo trì), `build` (Docker/build), `ci` (pipeline), `perf` (hiệu năng), `revert` (hoàn tác).
- `scope` tùy chọn, theo khối của repo:
  - Hệ thống: `repo`, `ci`, `docker`, `api`, `docs`.
  - Dữ liệu & đặc trưng: `data` (pipeline DuckDB, zero-fill, data quality), `features` (lag, shifted rolling, lịch).
  - Đánh giá & mô hình: `eval` (rolling-origin, WAPE/MAE/Bias, leakage), `models` (`ridge`, `lgbm`, baseline).
  - Mô phỏng & tài liệu: `sim` (simulator, policy, KPI, frontier), `docs` (kèm `arch`, `release`, `model-card`, `error-analysis`).
- `summary` ngắn, tiếng Anh, bắt đầu chữ thường, không chấm cuối; tối đa 72 ký tự.

```text
feat(features): add shifted rolling stats with causal shift(1)
fix(eval): count rolling-origin folds back from T_end
test(eval): assert horizon-aware lag availability for h=1h
feat(sim): add idle_count + heapq dispatch engine
fix(sim): conserve fleet count across reposition events
docs(release): finalize v1.0.0 readme and limitations
```

Mỗi commit chứa một thay đổi logic. Trước khi commit:
- `uv run ruff check`, `uv run ruff format --check`, `uv run pytest` xanh 100%; đọc diff và chạy `git diff --check`. (Local cần `--system-certs` sau `uv` do proxy CA.) `pytest` chỉ áp dụng khi `src/`/`tests/` đã có code — test đầu tiên ra đời ở W1.9; trước đó chưa có test để chạy.
- Không đưa secret, `.env`, file sinh ra vào commit. Dữ liệu lớn (`data/`, `*.parquet`, model `*.txt`) không commit vào git — tải từ NYC TLC bằng `scripts/download_data.py`; chỉ fixture nhỏ `tests/fixtures/` (< 1 MB) được commit.
- File toán lõi (metric, Ridge nghiệm đóng, splitter, leakage, bảo toàn simulator): áp dụng test-first (viết test trước, code sau) và review kỹ trước khi commit.
- Summary trung thực: không ghi `production-scale` khi mới demo; không claim hiệu quả tuyệt đối ngoài thực địa cho KPI simulator (chỉ so sánh tương đối giữa các policy); đổi claim thực nghiệm phải kèm cập nhật Limitations trong `README.md` / `docs/model_card.md` (viết ở W7).

Breaking change: thêm `!` sau type/scope và footer `BREAKING CHANGE:` giải thích cách nâng cấp.

Milestone: gắn tag annotated `v1.0.0` khi phát hành (sau khi đạt 100% Release Gate).

PR ghi ngắn thay đổi và cách kiểm tra. Cập nhật tài liệu trong cùng PR khi đổi API, công thức, schema hoặc cách chạy.