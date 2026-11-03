# Industrial Data Agent

Tự động thu thập dữ liệu **tỉnh / thành phố** và **khu công nghiệp (KCN)** của Việt Nam từ web: tìm nguồn → đọc trang →
LLM trích xuất theo schema → kiểm tra, gộp nhiều nguồn thành 1 bản ghi, kèm nguồn của từng trường.

**Dữ liệu thu thập**

| Tỉnh (17 nhóm, 61 trường) | KCN (14 nhóm, 68 trường) |
|---|---|
| Địa kinh tế | Định danh |
| Hệ sinh thái | Vị trí |
| Nguồn nhân lực | Bản đồ quy hoạch |
| Chi phí nhân công | Quy mô đất |
| Hạ tầng giao thông | Lợi thế vị trí |
| Hạ tầng viễn thông | Thời gian hoạt động |
| Đất công nghiệp | Hạ tầng kỹ thuật |
| Chi phí đất công nghiệp | Lao động |
| Chi phí mặt bằng kinh doanh | Hạ tầng xã hội |
| Chi phí tiện ích | Dịch vụ hỗ trợ |
| Chi phí nhà ở | Ngành thu hút đầu tư |
| Hiệu quả chính quyền địa phương | Giá thuê và phí hạ tầng |
| Mức độ can thiệp của chính trị vào kinh doanh | Chi phí xây dựng |
| Ưu đãi đầu tư | Chi phí đầu tư – vận hành |
| Thủ tục cấp phép đầu tư | |
| Kinh nghiệm của những nhà đầu tư trước đó | |
| Nguồn nguyên liệu và hàng hóa trung gian | |

## Quy trình hoạt động

```
Trình duyệt ──▶ planner   :8080  (giao diện web + điều phối LangGraph: executor ──▶ validator)
                   ├──▶ tools     :8000  tìm kiếm (Tavily) + tải, làm sạch trang
                   └──▶ extractor :8001  trích xuất bằng LLM (OpenAI GPT-6 Luna)
```

1. Chọn tỉnh / KCN trên giao diện (34 tỉnh, 735 KCN).
2. Lấy nguồn: link trong kho link + kết quả tìm kiếm Tavily.
3. Đọc trang: bỏ menu / header / footer, giữ nội dung chính, bảng và ảnh.
4. Trích xuất: lọc đoạn liên quan → 4 lượt LLM song song → chuẩn hóa đơn vị, giá thuê, tỷ giá.
5. Kiểm tra và gộp: loại giá trị phi lý → gộp các nguồn (ưu tiên chủ đầu tư, gov.vn, số liệu mới) → thiếu trường quan
   trọng thì tìm bổ sung 1 vòng.
6. Kết quả hiện trên web, ghi vào `output/<Tên thực thể>/` và kho `data/thuctap.db`. Hồ sơ đã có trong kho được hiện
   lại, không chạy lại; muốn chạy lại thì bấm "Chạy lại" trên hồ sơ.

Mỗi thực thể mất khoảng 1–2 phút, chi phí OpenAI ước tính 0,05–0,1 USD.

## Endpoint

| Service | Endpoint | Mô tả |
|---|---|---|
| planner :8080 | `GET /` | Giao diện web |
| | `POST /api/ask-manual` | Chạy pipeline: `{"items": [{"entity_type": "province" \| "industrial", "name": "Hà Tĩnh", "force_refresh": false}]}` |
| | `GET /api/records`, `GET /api/record?entity_type=&name=` | Hồ sơ đã lưu |
| tools :8000 | `POST /api/v1/search/{province\|industrial}` | Tìm kiếm Tavily |
| | `POST /api/v1/scrape` | Tải và làm sạch trang |
| extractor :8001 | `POST /extract/{province\|industrial}` | Trích xuất 1 trang |
| | `GET /schema/{province\|industrial}` | Schema |

Mỗi service có `GET /health` và tài liệu tương tác ở `http://localhost:<cổng>/docs`.

## Cài đặt và chạy

### 1. Cấu hình

```powershell
Copy-Item .env.example .env
```

Điền 2 key vào `.env` (mỗi biến 1 dòng, không dấu ngoặc kép); các tham số khác đã có mặc định, giải thích trong
`.env.example`:

```dotenv
TAVILY_API_KEYS=tvly-xxxxxxxx,tvly-yyyyyyyy   # https://app.tavily.com, nhiều key cách nhau dấu phẩy
OPENAI_API_KEY=sk-xxxxxxxx                    # https://platform.openai.com/api-keys
```

### 2a. Docker
```powershell
.\run-docker.ps1          # build + khởi động; status / logs / down
```

Mở **http://localhost:8080**.

### 2b. Môi trường ảo Python 3.11+

Cài lần đầu:

```powershell
cd tools;     python -m venv .venv; .venv\Scripts\python.exe -m pip install -e .;               cd ..
cd extractor; python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt; cd ..
cd planner;   python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt; cd ..
```

Chạy:

```powershell
.\run-venv.ps1            # khởi động 3 service nền; status / logs / down
```

Không chạy Docker và venv cùng lúc (trùng cổng 8000 / 8001 / 8080).
