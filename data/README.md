# Data

The image frames are not stored in this repository (about 270 MB). The
pipeline expects them here:

```
data/frames/270.png
data/frames/271.png
...
data/frames/413.png
```

## The frames

144 consecutive grayscale images (2352 x 1728 px) from the Chang'e-5 landing
camera (LCAM), taken on 1 December 2020 after the lander pitched over to look
straight down, up to touchdown. They are level 2A products released by the
Ground Research and Application System of China's Lunar and Planetary
Exploration Program at <https://moon.bao.ac.cn>. Frame `k` here is LCAM image
number `k + 1` of the descent sequence, converted to 8-bit PNG.

Any other image sequence from a downward-looking camera can be used instead.
The frame number is the last integer in each file name, so `270.png`,
`frame_0270.png` and `img270.jpg` are all frame 270.

## Camera constants

`configs/change5_lcam.json` holds what cannot be measured from the images:

| Key | Meaning | Source |
|-----|---------|--------|
| `focal_length_px` | focal length in pixels at full resolution | the camera's published 59 x 45 degree field of view over 2352 x 1728 px; good to about 1 % |
| `frame_interval_s` | nominal time between frames | the camera's rate of one image per second |
| `anchor_frame`, `anchor_altitude_m` | one known altitude, which sets the scale | about 100 m at frame 381, from the radio-tracking reconstruction in *Remote Sensing* 13, 4837 (2021); approximate |

Every value is optional. Without the anchor, lengths are relative to the
first frame's altitude; without the focal length, only altitude is
reconstructed; without the frame interval, time is counted in frames.
