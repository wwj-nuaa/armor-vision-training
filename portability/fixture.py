"""Generate a small deterministic video. No training or camera files are used."""
import cv2
import numpy as np
from pathlib import Path


def make_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (3840, 2160))
    if not writer.isOpened():
        raise OSError(path)
    try:
        for i in range(8):
            img = np.full((2160, 3840, 3), (74, 76, 78), np.uint8)
            for side in range(2):
                x = 1190 + 1170 * side + 12 * i
                y = 1150 + 36 * side
                cv2.rectangle(img, (x-340, y-170), (x+340, y+170), (28, 26, 25), -1)
                cv2.rectangle(img, (x-335, y-172), (x+335, y-144), (153, 153, 153), -1)
                cv2.rectangle(img, (x-335, y+60), (x+335, y+75), (123, 125, 126), -1)
                for dx in [-240, 240]:
                    cv2.circle(img, (x+dx, y+125), 94, (15, 17, 18), -1)
                patch = np.full((234, 286, 3), (41, 39, 39), np.uint8)
                cv2.rectangle(patch, (42, 28), (244, 206), (87, 82, 84), -1)
                mask = np.zeros(patch.shape[:2], np.uint8)
                cv2.rectangle(mask, (51, 36), (235, 198), 255, 12)
                cv2.fillPoly(mask, [np.int32([[101,97],[146,56],[171,56],[171,177],
                                             [133,177],[133,104],[101,111]])], 255)
                mask[::9] = 40
                glow = cv2.GaussianBlur(mask,(0,0),8).astype(float)
                light = cv2.GaussianBlur(mask,(5,5),1).astype(float)
                patch = patch.astype(float)
                for c, weight in enumerate(([.20,.64,1.5] if not side else [1.5,.76,.16])):
                    patch[:,:,c] += weight * (light + .48 * glow)
                patch = cv2.warpAffine(np.clip(patch,0,255).astype(np.uint8),
                                       cv2.getRotationMatrix2D((143,117), 3-6*side, .78+.05*i),
                                       (286,234),borderValue=(28,26,25))
                img[y-117:y+117,x-143:x+143] = patch
            writer.write(img)
    finally:
        writer.release()


if __name__ == '__main__':
    import sys
    make_clip(Path(sys.argv[1]))
