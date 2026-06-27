import sys
import tkinter as tk
from pathlib import Path
from PIL import Image, ImageTk
import threading
import subprocess

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.append(str(PROJECT_ROOT))

from src.mask_detection import run_mask_detection
from src.object_detection import run_object_detection


def run_emotion_detection():
    subprocess.Popen([sys.executable, str(PROJECT_ROOT / "src" / "face_emotion.py")], cwd=PROJECT_ROOT)


def object_detect():
    threading.Thread(target=run_object_detection).start()


def run_hand_gesture():
    try:
        python_path = PROJECT_ROOT / "hand_env" / "Scripts" / "python.exe"
        script_path = PROJECT_ROOT / "src" / "hand_gesture.py"
        subprocess.Popen([str(python_path), str(script_path)], cwd=PROJECT_ROOT)
    except Exception as e:
        print("Error launching Hand Gesture:", e)


def button4_action():
    threading.Thread(target=run_mask_detection).start()


def exit_app():
    root.destroy()


root = tk.Tk()
root.title("AI Recognition System")
root.geometry("500x550")
root.configure(bg="lightblue")

title = tk.Label(root, text="AI Recognition System", font=("Arial", 20, "bold"), bg="lightblue")
title.pack(pady=10)

try:
    img = Image.open(PROJECT_ROOT / "face_recognization" / "pro.png")
    img = img.resize((200, 150))
    photo = ImageTk.PhotoImage(img)

    img_label = tk.Label(root, image=photo, bg="lightblue")
    img_label.pack(pady=10)
except Exception:
    img_label = tk.Label(root, text="[Image Here]", bg="lightblue")
    img_label.pack(pady=10)

btn1 = tk.Button(root, text="Mask Detection", width=20, height=2, command=button4_action, bg="white")
btn1.pack(pady=8)

btn2 = tk.Button(root, text="Object Detection", width=20, height=2, command=object_detect, bg="white")
btn2.pack(pady=8)

btn3 = tk.Button(root, text="Hand Gesture Detection", command=run_hand_gesture, width=20, height=2, bg="white")
btn3.pack(pady=8)

btn_exit = tk.Button(root, text="Exit", width=20, height=2, command=exit_app, bg="red", fg="white")
btn_exit.pack(pady=15)

root.mainloop()
