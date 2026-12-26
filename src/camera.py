import cv2

def start_camera():
    camera = cv2.VideoCapture(0)

    while True:
        ret, frame = camera.read()

        if not ret:
            break

        cv2.imshow("VISIONIQ AI", frame)

        if cv2.waitKey(1) == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_camera()
