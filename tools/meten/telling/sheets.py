import sys, glob, cv2, numpy as np
def stack(prefix, per=3):
    out = []
    for line_files in {}.fromkeys(f.rsplit('_', 1)[0] for f in sorted(glob.glob(prefix + '_*_[0-9][0-9].jpg'))):
        fs = sorted(glob.glob(line_files + '_[0-9][0-9].jpg'))
        for i in range(0, len(fs), per):
            ims = [cv2.imread(f) for f in fs[i:i + per]]
            w = max(im.shape[1] for im in ims)
            ims = [cv2.copyMakeBorder(im, 0, 6, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 80)) for im in ims]
            fn = f'{line_files}_sheet{i // per}.png'; cv2.imwrite(fn, np.vstack(ims)); out.append(fn)
    return out
if __name__ == '__main__': print('\n'.join(stack(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)))
