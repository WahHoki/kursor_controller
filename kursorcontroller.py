import cv2
import mediapipe as mp
import pyautogui
import numpy as np

cv2.ocl.setUseOpenCL(True)
# Inisialisasi
mp_hands = mp.solutions.hands
# Inisialisasi dengan performa tinggi
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,       # 0 untuk tercepat, 1 untuk seimbang
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)
frame_r = 100 # Frame reduction
p_loc_x, p_loc_y = 0, 0 # Lokasi sebelumnya untuk smoothing
smooth = 5 # Faktor kehalusan pergerakan

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    h, w, c = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            # Ambil koordinat landmark penting
            lm = hand_lms.landmark
            # 4:Jempol, 8:Telunjuk, 12:Tengah
            t_tip = lm[4]
            i_tip = lm[8]
            m_tip = lm[12]

            # Cek apakah jari telunjuk dan tengah sedang diangkat (Scrolling Mode)
            # Jika ujung jari lebih tinggi (nilai y lebih kecil) dari sendi bawahnya
            index_up = i_tip.y < lm[6].y
            middle_up = m_tip.y < lm[10].y

            # 1. MODE SCROLL (2 Jari diangkat)
            if index_up and middle_up:
                cv2.putText(img, "MODE: SCROLL", (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
                # Gunakan pergerakan y telunjuk untuk scroll
                if i_tip.y < 0.4: # Tangan di atas
                    pyautogui.scroll(100)
                elif i_tip.y > 0.6: # Tangan di bawah
                    pyautogui.scroll(-100)

            # 2. MODE KURSOR (Hanya 1 Jari Telunjuk diangkat)
            elif index_up:
                cv2.putText(img, "MODE: MOUSE", (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
                
                # Mapping koordinat
                mx = np.interp(i_tip.x * w, (frame_r, w - frame_r), (0, screen_w))
                my = np.interp(i_tip.y * h, (frame_r, h - frame_r), (0, screen_h))

                # Smoothing (Mencegah kursor bergetar)
                c_loc_x = p_loc_x + (mx - p_loc_x) / smooth
                c_loc_y = p_loc_y + (my - p_loc_y) / smooth
                
                pyautogui.moveTo(c_loc_x, c_loc_y, _pause=False)
                p_loc_x, p_loc_y = c_loc_x, c_loc_y

                # 3. LOGIKA KLIK (Jempol + Telunjuk bersentuhan)
                dist_click = np.sqrt((i_tip.x - t_tip.x)**2 + (i_tip.y - t_tip.y)**2)
                if dist_click < 0.04:
                    pyautogui.click()
                    cv2.circle(img, (int(i_tip.x*w), int(i_tip.y*h)), 20, (0, 255, 0), cv2.FILLED)

    cv2.imshow("AI Hand Controller", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
