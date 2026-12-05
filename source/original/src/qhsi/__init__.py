"""QHSI — khung tính toán lai lượng tử–cổ điển cho ảnh siêu phổ.

Ánh xạ package <-> nội dung đề cương (xem CLAUDE.md §0):

    data/         NC 3.0   registry dữ liệu, loader
    features/     NC 3.1.3 giảm chiều liên tục (qPCA, QAE, MPS)
    encoding/     NC 3.1.1-3.1.2 mã hóa phổ / ảnh lượng tử
    bandsel/      NC 3.1.4-3.1.6 chọn băng (QUBO, QAOA, annealing)
    models/       NC 3.2   mô hình lai ít mẫu
    unmixing/     NC 3.3   bài toán ngược, giải trộn phổ
    uncertainty/  NC 3.4   ít nhãn, định lượng bất định
    eval/         NC 3.5   giao thức đánh giá thống nhất
"""

__version__ = "0.1.0"
