import cv2
import numpy as np
import pandas as pd

NOME_DO_SEU_VIDEO = 'videopendulo5.mp4' 
ARQUIVO_DE_SAIDA = 'dados_pendulo.csv'


hsv_lower = np.array([0, 0, 170])
hsv_upper = np.array([179, 40, 255])
#------------------------

cap = cv2.VideoCapture(NOME_DO_SEU_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Iniciando análise do vídeo. FPS: {fps:.2f}. Pressione 'q' para parar.")

data_points = []
frame_number = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 100: # Ignora pequenos ruídos
            M = cv2.moments(c)
            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])
            time_s = frame_number / fps
            data_points.append({'tempo_s': time_s, 'x_px': center_x, 'y_px': center_y})
            cv2.circle(frame, (center_x, center_y), 10, (0, 255, 0), 2)
    
    cv2.imshow('Rastreando o Pêndulo...', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_number += 1

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(data_points)
df.to_csv(ARQUIVO_DE_SAIDA, index=False)
print(f"\n--- SUCESSO! Análise concluída. Os dados foram salvos no arquivo '{ARQUIVO_DE_SAIDA}'. ---")