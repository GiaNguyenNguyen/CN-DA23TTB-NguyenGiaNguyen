Phân tích dữ liệu môi trường và xây dựng mô hình dự đoán nguy cơ cháy rừng
[Đọc báo cáo](./DoAnChuyenNganh_DuDoanChayRung.pdf) · [Xem poster](./Poster_NguyenGiaNguyen.png) · [Mở notebook chính](./04_KNN_LR_Log_Standardization_120DacTrung.ipynb) · Hướng dẫn chạy

Đồ án sử dụng 15 biến môi trường trong 60 ngày liên tiếp tại cùng một vị trí để ước tính nguy cơ cháy rừng vào ngày thứ 61. Mỗi mẫu dữ liệu tương ứng với một chuỗi 60 ngày, định danh bằng window_id.

Trong thử nghiệm với 120 đặc trưng thống kê, KNN đạt Average Precision (AP) 0,5059 trên tập kiểm định và 0,5135 trên tập kiểm tra nội bộ. Ở ngưỡng cảnh báo 0,2679, mô hình phát hiện 65,55% số mẫu có cháy. Trong 100 cảnh báo, khoảng 41 trường hợp thực sự có cháy.
Xem nhanh kết quả trong notebook 04
Mục 10.4 cho biết cấu hình được chọn. Mục 11.2–11.3 trình bày các chỉ số và ma trận nhầm lẫn. Mục 12.1 dự đoán trên dữ liệu Kaggle. Mục 12.2 tổng hợp kết quả cuối cùng.

Các notebook trong kho mã nguồn
Notebook	Nội dung thực nghiệm	Mục trong báo cáo
[01 · Sáu mô hình](./01_SauMoHinh_123DacTrung.ipynb)	So sánh Logistic Regression, Random Forest, Gradient Boosting, XGBoost và LightGBM trên 123 đặc trưng. LSTM nhận chuỗi 60 ngày × 15 biến.	3.15, 4.2
[02 · Tương quan và lựa chọn biến](./02_TuongQuan_BienBenVung_LamDay.ipynb)	So sánh 15 biến gốc, 14 biến có tương quan ổn định và 38 biến sau khi bổ sung sai phân và thống kê trượt.	3.16, 4.3
[03 · VIF, cân bằng lớp và SHAP](./03_VIF_CanBangLop_TinhChinh_SHAP.ipynb)	Kiểm định tương quan, xử lý đa cộng tuyến, thử giảm mẫu và gán trọng số lớp, tinh chỉnh mô hình và phân tích SHAP.	3.17, 4.4
[04 · KNN và hồi quy logistic với 120 đặc trưng](./04_KNN_LR_Log_Standardization_120DacTrung.ipynb)	Xử lý phân bố lệch, chuẩn hóa, lựa chọn cấu hình và dự đoán nguy cơ cháy ngày thứ 61.	3.18, 4.5, 4.7–4.8
[05 · KNN và hồi quy logistic với 900 cột](./05_KNN_LR_KhongTrichXuat_900Cot.ipynb)	Giữ 60 giá trị theo ngày của mỗi biến để đối chiếu với cách dùng 120 đặc trưng thống kê.	3.19, 4.6
Các notebook dùng chung ba tệp dữ liệu gốc. Có thể chạy riêng notebook 04 để tái hiện thử nghiệm chính. Một số giai đoạn chia dữ liệu theo các tỷ lệ khác nhau, vì vậy chỉ nên so sánh trực tiếp các mô hình trên cùng tập đánh giá.
Dữ liệu
Nguồn dữ liệu là cuộc thi Spatiotemporal Wildfire Prediction trên Kaggle. Trong 89.026 mẫu có nhãn, 23.208 mẫu có cháy (26,07%) và 65.818 mẫu không cháy (73,93%).
Tệp	Số dòng	Nội dung
train_features.csv	5.341.560	Các quan sát theo ngày của 89.026 mẫu có nhãn
train_labels.csv	89.026	Nhãn ngày thứ 61 của mỗi mẫu, với 1 là có cháy và 0 là không cháy
test_features.csv	2.266.380	Các quan sát theo ngày của 37.773 mẫu Kaggle chưa có nhãn
Notebook 04 chia dữ liệu theo vị trí địa lý. Các chuỗi cùng vị trí thuộc cùng một tập trong lần chia này.
Tập	Số mẫu	Vai trò
Huấn luyện (Train)	56.768	Ước lượng tham số tiền xử lý và huấn luyện mô hình
Kiểm định (Validation)	14.238	Chọn cấu hình theo AP và chọn ngưỡng phân loại theo F1
Kiểm tra nội bộ (Test)	18.020	Đánh giá cấu hình và ngưỡng đã chọn
Hướng dẫn chạy
1. Chuẩn bị dữ liệu
Tải kho mã nguồn bằng Code → Download ZIP trên GitHub và giải nén. Tải dữ liệu từ mục Data trên Kaggle, sau đó đặt ba tệp CSV cùng thư mục với các notebook.
2. Khởi động Jupyter Notebook
Mở Anaconda Prompt hoặc terminal tại thư mục vừa giải nén. Với notebook 04 và 05, cài các thư viện bằng lệnh sau.
python -m pip install notebook numpy pandas scipy scikit-learn matplotlib seaborn threadpoolctl joblib
Nếu chạy thêm các notebook 01–03, cài các thư viện phục vụ mô hình mở rộng và phân tích SHAP.
python -m pip install xgboost lightgbm tensorflow shap
Khởi động Jupyter trong cùng môi trường Python.
jupyter notebook
3. Chạy thử nghiệm chính
Mở [04_KNN_LR_Log_Standardization_120DacTrung.ipynb](./04_KNN_LR_Log_Standardization_120DacTrung.ipynb). Giữ CHE_DO_NHANH = False và SEED = 42 tại ô 1.1, rồi chạy các ô theo thứ tự từ đầu đến cuối bằng Run All Cells.

Nếu lưu dữ liệu ở thư mục khác, có thể thêm một ô trước mục 1.2 của notebook 04 và thay đường dẫn ví dụ bằng đường dẫn trên máy.
import os
os.environ["DATA_DIR"] = r"D:\DuDoanChayRung\data"
4. Xuất dự đoán ngày thứ 61
Khi có test_features.csv, ô 12.1 tạo bảng submission. Để lưu kết quả, bỏ dấu # trước dòng sau trong ô 12.1 hoặc chạy dòng này trong một ô mới sau khi bảng đã được tạo.
submission.to_csv("submission.csv", index=False)
Tệp gồm hai cột, window_id là mã mẫu và y là điểm nguy cơ liên tục từ 0 đến 1. Trong lần chạy của báo cáo, 15.719 trên 37.773 mẫu đạt ngưỡng cảnh báo (41,61%). Tập Kaggle chưa có nhãn thật nên chưa thể xác định bao nhiêu cảnh báo đúng hoặc tính AP trên tập này.
Cấu hình và kết quả
Notebook 04 áp dụng log1p cho lượng mưa (pr), độ ẩm riêng (sph), tốc độ gió (vs) và độ hụt áp suất hơi (vpd). Mỗi biến có 8 thống kê gồm trung bình, độ lệch chuẩn, giá trị nhỏ nhất, giá trị lớn nhất, giá trị ngày cuối, trung bình 7 ngày, trung bình 30 ngày và độ dốc. Tổng cộng 15 × 8 = 120 đặc trưng.

Mô hình dùng StandardScaler với tham số học từ tập huấn luyện. KNN xét 15 láng giềng và gán trọng số lớn hơn cho mẫu gần hơn (weights="distance"). Phương án này giữ nguyên tỷ lệ lớp cháy và không cháy.
So sánh hai mô hình trên 120 đặc trưng
Mô hình	AP kiểm định	AP kiểm tra nội bộ	Ngưỡng	Precision	Recall	F1-score
KNN	0,5059	0,5135	0,2679	0,4108	0,6555	0,5051
Hồi quy logistic	0,4083	0,4133	0,2187	0,3326	0,7796	0,4663
Mỗi mô hình dùng ngưỡng tối đa hóa F1 trên tập kiểm định. Các cột Precision, Recall và F1-score là kết quả trên tập kiểm tra nội bộ. KNN có AP cao hơn, còn hồi quy logistic phát hiện được tỷ lệ mẫu cháy cao hơn ở ngưỡng đã chọn.
So sánh hai cách biểu diễn chuỗi với KNN
Đầu vào	AP kiểm định	AP kiểm tra nội bộ
120 đặc trưng thống kê	0,5059	0,5135
900 giá trị theo ngày	0,4362	0,4443
AP kiểm tra nội bộ chênh lệch 0,0692. Hai thử nghiệm còn khác nhau về cách chuẩn hóa và phạm vi tinh chỉnh nên chưa thể quy toàn bộ chênh lệch cho việc trích xuất đặc trưng.

Các kết quả trên lấy từ Bảng 4.24 và 4.28 trong [báo cáo đồ án](./DoAnChuyenNganh_DuDoanChayRung.pdf). Mô hình cần được kiểm chứng thêm ở địa điểm và thời điểm mới trước khi áp dụng vào cảnh báo thực tế.
Thông tin đồ án
Nguyễn Gia Nguyên · MSSV 110123239 · Lớp DA23TTB
Giảng viên hướng dẫn ThS. Phạm Thị Trúc Mai
Khoa Công nghệ Thông tin, Trường Kỹ thuật và Công nghệ, Đại học Trà Vinh
Đồ án chuyên ngành, năm 2026
