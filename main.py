import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DT = 0.1
NUM_STEPS = 100
V_X, V_Y = 1.0, 0.5  # Vận tốc thực giả định
STD_RHO = 0.5        # Độ lệch chuẩn nhiễu khoảng cách
STD_THETA = 0.05     # Độ lệch chuẩn nhiễu góc (radian)

#Hàm tạo dữ liệu thực tế và đo lường
def generate_data():
    true_statement = []
    measurements = []

    x, y = 0.0, 0.0
    for _ in range(NUM_STEPS):
        #Câp nhật vị trí thực tế
        x += V_X * DT
        y += V_Y * DT
        true_statement.append([x, y, V_X, V_Y])

        #Tạo nhiễu cho khoảng cách và góc
        rho = np.sqrt(x**2 + y**2) + np.random.normal(0, STD_RHO)
        theta = np.arctan2(y, x) + np.random.normal(0, STD_THETA)
        measurements.append([rho, theta])
    return np.array(true_statement), np.array(measurements)

#Hàm Jacob
def get_jacobian(x_state):
    x, y, v_x, v_y = x_state
    demon = x**2 + y **2

    # Đảm bảo rằng mẫu số không bằng 0 để tránh lỗi chia cho 0
    demon = max(demon, 1e-6)
    sqrt_demon = np.sqrt(demon)

    H = np.array([
        [x/sqrt_demon, y/sqrt_demon, 0, 0],
        [-y/demon, x/demon, 0, 0]
    ])
    return H

#Hàm chuẩn hóa góc để đảm bảo nó nằm trong khoảng [-pi, pi]
def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

#Hàm mô phỏng Kalman Filter
def simulate_kalman_filter():
    #Tạo dữ liệu thực tế và đo lường
    true_data, measurements = generate_data()

    #Lưu dữ liệu thực tế và đo lường vào file CSV
    pd.DataFrame(true_data, columns=['X', 'Y', 'V_X', 'V_Y']).to_csv('true_data.csv', index=False)
    pd.DataFrame(measurements, columns=['Rho', 'Theta']).to_csv('measurements.csv', index=False)

    # Khởi tạo vị trí ban đầu 
    rho0, theta0 = measurements[0]
    X = np.array([rho0 * np.cos(theta0), rho0 * np.sin(theta0), 0.0, 0.0]) #Trạng thái ban đầu
    P = np.eye(4) * 1.0 #Ma trận hiêu phương sai sô ban đầu
    F = np.array([[1, 0, DT, 0],
                [0, 1, 0, DT],
                [0, 0, 1, 0],
                [0, 0, 0, 1]])

    Q = np.eye(4) * 0.1 #Ma trận hiêu phương sai quá trình
    R = np.array([STD_RHO**2, STD_THETA**2]) #Ma trận hiêu phương sai nhiễu đo

    result = []
    for i in range(NUM_STEPS):
        #Dự đoán
        X = F @ X
        P = F @ P @ F.T + Q

        H = get_jacobian(X)

        #Cập nhật
        rho_pred = np.sqrt(X[0]**2 + X[1]**2)
        rho_pred = max(rho_pred, 1e-6)
        theta_pred = np.arctan2(X[1], X[0])
        z_pred = np.array([rho_pred, theta_pred])

        #Tính toán Kalman Gain
        S = H @ P @ H.T + np.diag(R)
        K = P @ H.T @ np.linalg.inv(S)

        #Cập nhật trạng thái và hiêu phương sai
        innovation = np.array(measurements[i]) - z_pred
        innovation[1] = normalize_angle(innovation[1])
        X = X + K @ innovation
        P = (np.eye(4) - K @ H) @ P
        result.append(X)
    
    pd.DataFrame(result, columns=['X', 'Y', 'V_X', 'V_Y']).to_csv('kalman_results.csv', index=False)
    pd.DataFrame(result, columns=['X', 'Y', 'V_X', 'V_Y']).plot(x='X', y='Y', label='Ước lượng Kalman Filter')


    #Vẽ dữ liệu thực tế và đo lường
    plt.figure(figsize=(10, 5))
    tp = pd.DataFrame(true_data, columns=['X', 'Y', 'V_X', 'V_Y'])
    tp.plot(x='X', y='Y', label='True Position', ax=plt.gca())
    er = np.array(measurements)
    plt.scatter(er[:, 0] * np.cos(er[:, 1]), er[:, 0] * np.sin(er[:, 1]), label='Số liệu đo', color='red', s=10)
    plt.title('Mô phỏng Kalman Filter cho theo dõi đối tượng chuyển động')
    plt.legend()

    #Hiển thị nhãn tung độ và hoành độ
    plt.xlabel('X Position')
    plt.ylabel('Y Position')

    #Hiển thị lưới và biểu đồ
    plt.grid(True)
    plt.show()

if __name__ == "__main__":    
    simulate_kalman_filter()
