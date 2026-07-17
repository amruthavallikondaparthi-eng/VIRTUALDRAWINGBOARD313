import cv2
from cvzone.HandTrackingModule import HandDetector

cap = cv2.VideoCapture(0)

detector = HandDetector(maxHands=1, detectionCon=0.8)

canvas = None
xp, yp = 0, 0

BLUE = (255, 120, 0)  # Cute blue (BGR)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = img.copy()
        canvas[:] = 0

    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        fingers = detector.fingersUp(hand)

        x, y = lmList[8][0], lmList[8][1]

        # Draw with Index Finger
        if fingers == [0, 1, 0, 0, 0]:

            cv2.circle(img, (x, y), 10, BLUE, cv2.FILLED)

            if xp == 0 and yp == 0:
                xp, yp = x, y

            cv2.line(canvas, (xp, yp), (x, y), BLUE, 6)

            xp, yp = x, y

        # Open Palm = Clear Canvas
        elif fingers == [1, 1, 1, 1, 1]:

            canvas[:] = 0
            xp, yp = 0, 0

            cv2.putText(
                img,
                "Canvas Cleared!",
                (170, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3,
            )

        else:
            xp, yp = 0, 0

    # Merge drawing with webcam
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, inv)
    img = cv2.bitwise_or(img, canvas)

    # Cute Header
    cv2.rectangle(img, (0, 0), (640, 60), (255, 210, 210), -1)
    cv2.putText(
        img,
        "Virtual Drawing Board",
        (130, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        BLUE,
        2,
    )

    cv2.imshow("Virtual Drawing Board", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()