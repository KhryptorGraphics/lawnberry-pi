"""Whether a picture holds anything to see.

A covered lens, the night, or a picture that is white or grey all over gives the detector nothing
to find, and "nothing found" must not then be read as "nothing there". Everything that looks
through the stereo camera's left eye shares this rule: the detector on the Hailo, the AI drive
loop, and the recordings, from the driver's seat to the labels made of them.
"""

from __future__ import annotations

from typing import Any

#: A picture holds nothing to see when, on every 8th pixel both ways (grey levels of 0..255),
#:
#: * it is dark: the brightest hundredth stays under this (a covered lens, the night, also with
#:   a lamp somewhere in it), or
#: * it is flat: the brightest and the darkest thousandth are less than this apart (white or
#:   grey all over: the sun in the lens, fog, a leaf on it). Thousandths, because a bird that
#:   covers less than a hundredth of an empty sky leaves only 11 between the hundredths.
#:
#: Measured on 2026-12-27, photos at the camera's 1280 x 960:
#:
#: * The mower's stereo camera with its lens covered gives noise, its brightest hundredth at 7
#:   (measured) and its thousandths 8 apart (modelled). Noise twice as strong would give 14 and
#:   17. Its left eye on the bench in daylight: 251 and 241.
#: * 4,797 real photos as they are: their brightest hundredth is at 51 or more, their
#:   thousandths 51 (fog on a beach) or more apart. 4,732 pictures of lawn and pasture, a
#:   mower's own camera among them: 181 and 155 or more. None is refused.
#: * The same photos darkened, with that noise added: 2 % are refused at a tenth of their
#:   brightness, 27 % at 7 % of it, all but one in a thousand at a twentieth. There a yard
#:   detector still found half of the people (89 in 100 as the photos are): the limit errs
#:   towards holding the mower.
LIMIT = 20
_EVERY = 8  # 19,200 pixels of a 1280x960 picture, a fraction of a millisecond

#: What the operator reads while the left eye sees nothing.
LEFT_LENS_BLIND = (
    "the left lens of the stereo camera sees nothing: "
    "is it covered, or is it too dark or too bright?"
)


def sees_nothing(picture: Any) -> bool:
    """True when ``picture`` (grey or BGR, as OpenCV reads it) holds nothing to see."""
    import numpy as np

    sample = picture[::_EVERY, ::_EVERY]
    if sample.ndim == 3:  # grey, weighted as OpenCV does it
        sample = (sample @ np.array((29, 150, 77), np.uint16)) >> 8
    low, most, high = np.percentile(sample, (0.1, 99, 99.9))
    return bool(most < LIMIT or high - low < LIMIT)  # dark, or flat
