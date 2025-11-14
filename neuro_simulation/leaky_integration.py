#%%
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

@dataclass
class LIFParameter:
    #不応期と膜時定数[ms]
    t_ref: float = 2.0
    t_cm : float = 10.0
    #　膜電位パラメーター
    v_rest: float = -70.0
    v_reset: float = -65.0
    v_thr: float = -40.0
    v_peak: float = 30.0

class LIF:
    def __init__(self, 
                 N=1,
                 dtype = np.float32,
                 param: LIFParameter = None):
        self.param = param if param is not None else LIFParameter() #毎回新しくインスタンス化
        self.N = int(N)
        self.v = np.full(self.N, self.param.v_reset, dtype=dtype)#初期状態の膜電位をN要素で用意
        self.v_show = self.v.copy()
        self.fire = np.zeros(self.N, dtype=bool)
        self.t_last = np.zeros(self.N, dtype=dtype)
        self.t_count = 0

    def update(self, v_e, dt):
        p = self.param
        t_now = dt * self.t_count

        for i in range(self.N):
            if t_now < self.t_last[i] + p.t_ref:
                self.fire[i] = False
                self.v_show[i] = self.v[i]
            
            self.v[i] += dt * ((-(self.v[i] - p.v_rest) + v_e) / p.t_cm)

            if self.v[i] >= p.v_thr:
                self.fire[i] = True
                self.v_show[i] = p.v_peak
                self.v[i] = p.v_reset
                self.t_last[i] = t_now
            else:
                self.fire[i] = False
                self.v_show[i] = self.v[i]

            self.t_count += 1
#%%
# ===== シミュレーション設定 =====
T = 500.0 #シュミレーション総時間[ms]
dt = 5 #更新間隔[ms]
all_steps = int(T/dt)
N = 1

#入力
t = (np.arange(1, all_steps+1, dtype=np.float32) * dt)
ve_1 = 35 * ((t > 50) & (t < 200))
ve_2 = 50 * ((t > 300) & (t < 400))
v_e = (ve_1 + ve_2).astype(np.float32)
v_e_mat = np.repeat(v_e[:, None], N, axis=1)

neurons = LIF(N=N, dtype=np.float32)
varr = np.zeros((all_steps, N), dtype=np.float32)

for i in range(all_steps):
    neurons.update(v_e_mat[i, :], dt)
    varr[i, :] =neurons.v_show

plt.figure(figsize=(6, 5))
plt.subplot(2, 1, 1)
plt.plot(t, varr[:, 0])
plt.ylabel("V (mV)")

plt.subplot(2, 1, 2)
plt.plot(t, v_e_mat[:, 0])
plt.ylabel("Current (arb.)")
plt.xlabel("Time (ms)")
plt.tight_layout()
plt.show()

