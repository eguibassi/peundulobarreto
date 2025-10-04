import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

ARQUIVO_DE_DADOS = 'dados_pendulo.csv'
df = pd.read_csv(ARQUIVO_DE_DADOS)

#  Análise do Movimento em X e Y ---
range_x = df['x_px'].max() - df['x_px'].min()
range_y = df['y_px'].max() - df['y_px'].min()
print(" Análise da Variação do Movimento ---")
print(f"Variação em X: {range_x:.1f} pixels")
print(f"Variação em Y: {range_y:.1f} pixels")
print("Conclusão: Como a variação em X é muito maior, podemos focar nela para analisar a oscilação.\n")

plt.figure(figsize=(12, 7))
plt.subplot(2, 1, 1)
plt.plot(df['tempo_s'], df['x_px'], '.', markersize=2, label='Posição X (movimento principal)')
plt.title('Comparação dos Movimentos em X e Y')
plt.ylabel('Posição X (pixels)')
plt.grid(True); plt.legend()
plt.subplot(2, 1, 2)
plt.plot(df['tempo_s'], df['y_px'], 'r.', markersize=2, label='Posição Y (desprezível)')
plt.xlabel('Tempo (s)'); plt.ylabel('Posição Y (pixels)')
plt.grid(True); plt.legend()
plt.show()

#  Ajuste da Equação do Oscilador Harmônico Amortecido ---
def oha_func(t, A, b, omega, phi, x0):
    return A * np.exp(-b * t) * np.cos(omega * t + phi) + x0

t_data = df['tempo_s']; x_data = df['x_px']
x0_guess = np.mean(x_data)
A_guess = (x_data.max() - x_data.min()) / 2


T_guess = 1.6  
omega_guess = 2 * np.pi / T_guess
p0 = [A_guess, 0.05, omega_guess, 0, x0_guess]

params, cov = curve_fit(oha_func, t_data, x_data, p0=p0, maxfev=10000)
errs = np.sqrt(np.diag(cov))
A, b, omega, phi, x0 = params
A_e, b_e, o_e, phi_e, x0_e = errs

Q = omega / (2 * b)
Q_err = Q * np.sqrt((o_e/omega)**2 + (b_e/b)**2)

print(": Resultados do Ajuste do Modelo Físico ---")
print(f"  Amplitude (A)             = {A:.2f} ± {A_e:.2f} pixels")
print(f"  Fator de Amortecimento (b)  = {b:.4f} ± {b_e:.4f} 1/s")
print(f"  Frequência Angular (ω)    = {omega:.4f} ± {o_e:.4f} rad/s")
print(f"  Fator de Qualidade (Q)      = {Q:.1f} ± {Q_err:.1f}")
print("---------------------------------------------------------")

plt.figure(figsize=(14, 7))
plt.plot(t_data, x_data, 'b.', label='Dados Experimentais')
texto_legenda = (f'Ajuste OHA\n'
                 f'$A = {A:.2f} \pm {A_e:.2f}$\n'
                 f'$b = {b:.4f} \pm {b_e:.4f}$\n'
                 f'$\\omega = {omega:.4f} \pm {o_e:.4f}$\n'
                 f'$Q = {Q:.1f} \pm {Q_err:.1f}$')
plt.plot(t_data, oha_func(t_data, *params), 'r-', label=texto_legenda)
plt.title('Ajuste da Curva para o Movimento do Pêndulo')
plt.xlabel('Tempo (s)'); plt.ylabel('Posição X (pixels)')
plt.legend(fontsize='large'); plt.grid(True)
plt.show()