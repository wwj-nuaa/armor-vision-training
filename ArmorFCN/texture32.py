import cv2
def plane(a):
    # Symmetric color contrast preserves blue LED strokes at the same gain as red.
    blue=cv2.extractChannel(a,0)
    red=cv2.extractChannel(a,2)
    return cv2.addWeighted(cv2.absdiff(blue,red),.76,cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),.24,0)
