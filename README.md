# 🤟 WLASL Sign Language Recognition — Streamlit Demo

Hệ thống nhận diện ngôn ngữ ký hiệu ASL thời gian thực sử dụng **Multi-Stream Transformer v5** cho 100 từ vựng WLASL thông dụng, kết hợp các chức năng luyện tập thử thách và học từ mới qua video mẫu.

---

## 📂 Cấu trúc dự án mới

```text
Sign_Recognition/
├── app.py                     # File chạy giao diện chính Streamlit
├── config/
│   └── config.py              # File cấu hình đường dẫn và các siêu tham số
├── src/
│   ├── keypoints.py           # Trích xuất keypoints với MediaPipe Holistic
│   ├── model.py               # Kiến trúc mô hình Multi-Stream Transformer
│   ├── normalization.py       # Chuẩn hóa dữ liệu xương
│   └── views/
│       ├── challenge.py       # Giao diện Luyện tập thử thách
│       ├── learning.py        # Giao diện Học từ mới qua video
│       └── webcam_demo.py     # Giao diện Nhận diện webcam thời gian thực
└── weights/
    ├── best_model.keras       # File trọng số mô hình đã huấn luyện
    ├── dictionary.json        # Cơ sở dữ liệu link video mẫu của 100 từ vựng
    └── label_map.csv          # File ánh xạ ID lớp thành nhãn tiếng Anh
```

---

## 🚀 Cài đặt nhanh

```bash
# 1. Tạo môi trường ảo python (venv)
python -m venv venv

# 2. Kích hoạt môi trường ảo
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 4. Khởi chạy ứng dụng Streamlit
streamlit run app.py
```

---

## 🌟 Các chức năng chính và Điểm nổi bật mới

### 1. 📷 Nhận diện trực tiếp qua Webcam (Webcam Demo)
* **Thu thập 60 khung hình một lần**: Khi nhấn bắt đầu, ứng dụng chỉ thu thập đúng 60 frames cử chỉ để dự đoán một lần duy nhất, tránh việc mô hình liên tục dự đoán lặp lại gây gián đoạn và quá tải tài nguyên hệ thống.

### 2. 🏆 Luyện tập thử thách (Challenge Mode)
* **Tự động hóa toàn diện**: Sau khi nhận diện chính xác từ khóa thử thách, hệ thống sẽ bắt đầu đếm ngược 5 giây. Hết 5 giây, một từ mới ngẫu nhiên sẽ được chọn và webcam **tự động bật lại** để người chơi tiếp tục thử thách mà không cần thao tác bấm nút thủ công liên tục.
* **Các nút điều khiển linh hoạt**:
  * **Từ tiếp theo**: Bỏ qua từ hiện tại và ngẫu nhiên từ khác lập tức.
  * **Chạy Webcam**: Kích hoạt webcam thủ công.
  * **Dừng**: Thoát khỏi chuỗi thử thách tự động đếm ngược và dừng webcam hoàn toàn.

### 3. 📖 Học từ mới qua Video mẫu (Learning Mode)
* **Giao diện từ điển ASL cao cấp**: Được thiết kế dưới dạng giao diện trang đơn (Single-page) hiện đại:
  * Trình phát video nằm ở trên cùng kèm tùy chọn chuyển đổi nhanh giữa các **biến thể video khác nhau** (tối đa 3 biến thể/từ).
  * Bộ lọc chữ cái ngang trực quan (A-Z) giúp duyệt nhanh.
  * Ô tìm kiếm hỗ trợ lọc nhanh theo thời gian thực.
  * Danh sách từ vựng dạng khung cuộn (scrollable container) hiển thị định dạng chuẩn: `• Tên_từ (TÊN_VIẾT_HOA)`.
* **Cơ sở dữ liệu động**: Tất cả các video được tải động từ `weights/dictionary.json` và lưu cache tối ưu bằng `@st.cache_data`. Không chứa bất kỳ liên kết tĩnh hay dữ liệu cứng nào trong code giao diện.

---

## 🛠️ Checklist trước khi demo

- [ ] File trọng số `best_model.keras` đặt trong thư mục `weights/`
- [ ] File ánh xạ `label_map.csv` và dữ liệu video `dictionary.json` đặt trong thư mục `weights/`
- [ ] Webcam hoạt động ổn định (`camera_idx = 0` hoặc cấu hình lại trong `config/config.py`)
- [ ] Người đứng cách camera ~1 mét, toàn bộ nửa thân trên và tay nằm trong khung hình.
- [ ] Ánh sáng xung quanh đủ tốt, không bị ngược sáng.
