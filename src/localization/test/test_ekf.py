import math
from localization.ekf import LocalizationEKF


def test_ekf_predict_and_update():
    ekf = LocalizationEKF()
    ekf.initialize(0.0, 0.0, 0.0, 10.0)
    for _ in range(10):
        ekf.predict(0.05, yaw_rate_rad_s=0.0, accel_x_mps2=0.0)
    x, y, yaw, v = ekf.state()
    assert math.isclose(x, 5.0, abs_tol=0.1)
    assert abs(y) < 1e-4

    ekf.update_odom(5.1, 0.05, 0.01, 10.0)
    ekf.update_gnss_xy(5.05, 0.0)
    x2, _, _, _ = ekf.state()
    assert 5.0 < x2 < 5.15
