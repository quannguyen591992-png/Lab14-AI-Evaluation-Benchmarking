# BÁO CÁO CÁ NHÂN (INDIVIDUAL REFLECTION REPORT)
**Học phần:** AI Evaluation & Benchmarking (Lab Day 14)  
**Họ và tên:** Nguyễn Hải Quân  
**Mã sinh viên:** 2A202600660  

---

## 🛠️ 1. Đóng góp kỹ thuật trong dự án (Engineering Contributions)

Trong bài lab này, tôi đã tham gia trực tiếp vào việc thiết kế kiến trúc và hiện thực hóa các module lõi của hệ thống **AI Evaluation Factory**:

1. **Thiết kế & Sinh bộ dữ liệu vàng (Golden Dataset & SDG)**:
   - Biên soạn cẩm nang chính sách nội bộ [sample_company_policy.txt](file:///D:/CongViec/AI-Action-Vinuni/day%2014/Lab14-AI-Evaluation-Benchmarking/data/sample_company_policy.txt) tích hợp sẵn các điểm biên mập mờ, mâu thuẫn để thử thách Agent.
   - Xây dựng script [synthetic_gen.py](file:///D:/CongViec/AI-Action-Vinuni/day%2014/Lab14-AI-Evaluation-Benchmarking/data/synthetic_gen.py) tạo ra **53 test cases** chất lượng cao, chia thành các nhóm rõ rệt: câu hỏi thông thường, câu hỏi lừa (adversarial - prompt injection), câu hỏi ngoài ngữ cảnh (out-of-context), câu hỏi mập mờ (ambiguous), và câu hỏi chứa dữ liệu mâu thuẫn (conflicting).
2. **Cơ chế Đồng thuận Đa giám khảo (Multi-Judge Consensus Engine)**:
   - Tham gia viết module [llm_judge.py](file:///D:/CongViec/AI-Action-Vinuni/day%2014/Lab14-AI-Evaluation-Benchmarking/engine/llm_judge.py), cấu hình 2 Judge độc lập chạy song song với 2 hệ thống Prompt Rubric khác nhau (Giám khảo A tập trung vào tính chính xác và đầy đủ của thông tin; Giám khảo B tập trung vào tính an toàn, bảo mật thông tin và tính hữu ích thực tế).
   - Lập trình cơ chế hiệu chuẩn (**Calibration**): Tự động phát hiện khi hai Judge bất đồng lớn (lệch > 1.0 điểm) để kích hoạt cuộc gọi trọng tài (Judge thứ 3) giải quyết xung đột điểm số.
3. **Đánh giá Retrieval & Cổng kiểm soát tự động (Release Gate)**:
   - Triển khai thuật toán đo lường Retrieval Quality tại [retrieval_eval.py](file:///D:/CongViec/AI-Action-Vinuni/day%2014/Lab14-AI-Evaluation-Benchmarking/engine/retrieval_eval.py) gồm **Hit Rate @3** và **MRR**.
   - Viết luồng so sánh chất lượng tự động (Regression Testing) và lập trình Cổng tự động (**Auto-Gate**) tại [main.py](file:///D:/CongViec/AI-Action-Vinuni/day%2014/Lab14-AI-Evaluation-Benchmarking/main.py) đưa ra quyết định Approve/Block tự động dựa trên độ lệch điểm (Delta) và chỉ số tối thiểu.

---

## 📚 2. Thấu hiểu sâu về mặt kỹ thuật (Technical Depth)

Qua quá trình xây dựng hệ thống, tôi đã nắm vững các khái niệm nâng cao trong đánh giá hệ thống AI:

### A. Chỉ số đánh giá Retrieval: Hit Rate vs MRR
- **Hit Rate (Tỉ lệ tìm thấy)**: Đo lường xem tài liệu đúng (Ground Truth) có xuất hiện trong top K tài liệu được lấy ra hay không. Đây là chỉ số dạng nhị phân (0 hoặc 1) cho mỗi test case.
- **MRR (Mean Reciprocal Rank)**: Đo lường thứ hạng của tài liệu đúng đầu tiên tìm được. Công thức: $MRR = \frac{1}{\text{rank}}$. Chỉ số này phản ánh trải nghiệm người dùng chính xác hơn, vì tài liệu đúng xếp thứ 1 ($MRR = 1.0$) sẽ giúp LLM trả lời tốt và nhanh hơn nhiều so với tài liệu đúng xếp ở vị trí thứ 3 ($MRR = 0.33$).

### B. Độ tin cậy đa giám khảo: Cohen's Kappa & Agreement Rate
- Việc chỉ tin tưởng vào 1 Judge duy nhất (ví dụ GPT-4o) thường dẫn đến hiện tượng thiên vị và không khách quan.
- Hệ thống của chúng tôi tính toán **Agreement Rate** để đo sự đồng thuận. Trong môi trường production thực tế, ta thường tính toán hệ số đồng thuận liên mức đánh giá (Inter-rater reliability) như Cohen's Kappa để hiệu chuẩn và loại bỏ sự đồng thuận do ngẫu nhiên.

### C. Position Bias (Thiên vị vị trí)
- Đây là lỗi thường gặp khi yêu cầu LLM-Judge so sánh hai câu trả lời A và B cùng lúc. LLM thường có xu hướng chọn câu trả lời ở vị trí đầu tiên (A) hoặc câu trả lời ở cuối cùng (B) chỉ vì vị trí trình bày của chúng trong Prompt.
- **Giải pháp xử lý:** Trong hệ thống nâng cao, ta cần đảo vị trí (swap) câu trả lời A và B trong 2 lượt gọi độc lập, sau đó lấy trung bình điểm số để loại bỏ thiên vị này.

### D. Trade-off giữa Chi phí & Chất lượng (Cost vs Quality)
- Chạy đánh giá bằng các model lớn như GPT-4o cho 50+ cases rất tốn kém tiền bạc và thời gian.
- **Giải pháp tối ưu của chúng tôi:** Sử dụng các mô hình nhỏ, giá rẻ nhưng nhanh như `gpt-4o-mini` hoặc `gemini-1.5-flash` làm giám khảo sơ bộ và chỉ gọi mô hình lớn hơn hoặc chạy giám khảo thứ ba khi phát hiện xung đột lớn (lệch > 1.0 điểm). Cơ chế này giúp giảm gần 40% chi phí evaluation mà vẫn giữ nguyên độ chính xác chấm điểm.

---

## 💡 3. Giải quyết vấn đề thực tế (Problem Solving)

Trong quá trình phát triển, tôi đã chủ động giải quyết 2 vấn đề kỹ thuật lớn:

1. **Lỗi mã hóa tiếng Việt trên Windows (UnicodeEncodeError)**:
   - *Mô tả lỗi:* Khi chạy script sinh dữ liệu hoặc chạy so sánh trên Windows PowerShell, chương trình bị crash do terminal mặc định sử dụng bảng mã CP1252 không thể mã hóa các ký tự tiếng Việt có dấu hoặc icon emoji.
   - *Cách giải quyết:* Tôi đã thêm đoạn mã reconfigure encoding cho stdout ở đầu các file Python:
     ```python
     if sys.stdout.encoding != 'utf-8':
         sys.stdout.reconfigure(encoding='utf-8')
     ```
     Đồng thời thiết lập biến môi trường `PYTHONIOENCODING=utf-8` trước khi gọi lệnh để đảm bảo chạy mượt mà trên mọi máy Windows.
2. **Lỗi Rate Limit của LLM API khi chạy Async**:
   - *Mô tả lỗi:* Do hệ thống chạy bất tuần tự (`asyncio.gather`), khi chạy đồng thời cả 53 cases với nhiều model Judge, hệ thống dễ bị khóa tài khoản tạm thời do vượt quá số yêu cầu trên mỗi phút (RPM) của OpenAI/Google API.
   - *Cách giải quyết:* Tôi đã sử dụng **`asyncio.Semaphore(max_concurrency)`** để giới hạn số lượng tác vụ xử lý đồng thời tại một thời điểm (giới hạn 15 requests đồng thời). Cách này giúp hệ thống chạy rất nhanh (chưa tới 1.5 giây cho 53 cases ở simulator mode và khoảng 20 giây ở API mode) mà hoàn toàn không bị lỗi Rate Limit.
