# Ma trận xác định dương và Cholesky

Mã thực nghiệm môn Tính toán khoa học: hệ lò xo hai tầng, Cholesky tam giác trên, so sánh bốn cách giải và khảo sát nhiễu tải. Không cần GPU, dữ liệu riêng hay API key.

## Google Colab

1. Mở [Google Colab](https://colab.research.google.com/) rồi chọn **Upload notebook** và mở `SPD_Colab.ipynb`. Nếu mở từ GitHub, dùng mục **GitHub** của hộp thoại mở notebook.
2. Dùng CPU và chọn **Runtime → Run all** trong phiên runtime mới. Các cell mã 2–4 ghi vào cùng một script tạm, nên chạy theo thứ tự.
3. Tải `SPD_KetQua_LanChay.zip` nếu cần lưu CSV/hình. Bản notebook nộp không có output lưu sẵn.

## Chạy bằng Python

Dùng Python 3.11–3.13. Trong môi trường ảo:

```bash
python -m pip install -r requirements.txt
python spd_experiment.py --output-dir outputs
```

## Kết quả chương trình sinh

- `two_stage.json`, `energy.pdf`: ma trận, nghiệm tĩnh, trị riêng, tần số riêng và đường đồng mức thế năng.
- `tests.csv`: 5 đầu vào hợp lệ và 9 đầu vào bị từ chối.
- `benchmark_raw.csv`, `benchmark_summary.csv`, `benchmark.pdf`: 144 lượt đo, trung vị và tứ phân vị, sai số tiến, phần dư và sai số ngược.
- `stiffness_sweep.csv`, `noise.csv`, `condition.pdf`: giảm độ cứng nền và nhiễu ngoại lực.
- `environment.json`: phiên bản thư viện, CPU và BLAS của lần chạy mới.

Báo cáo dùng số đo lịch sử riêng. Mỗi lần chạy tạo số đo mới, phụ thuộc phần cứng và thư viện. Benchmark giữ cỡ mẫu 200, 500, 1000 và 2000, 9 lần đo cho mỗi phương pháp và giới hạn một luồng BLAS; không tính JIT lần đầu. Tải thử và chuỗi nhiều tầng là dữ liệu mô phỏng, không phải dữ liệu đo chuyển vị từ bài báo thực nghiệm.

Tham số lò xo và khối lượng hai tầng: Habegger, Hassan & Oliver (2022), DOI [10.3390/vibration5040040](https://doi.org/10.3390/vibration5040040). Cholesky tham khảo Holmes (2023), §3.7.
