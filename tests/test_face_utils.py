import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inference.face_utils import padded_box, Smoother
import numpy as np

def test_padding_clipped():
    assert padded_box((0,0,100,100),(110,110,3)) == (0,0,110,110)

def test_smoothing_and_reset():
    s=Smoother(); s.update((0,0,100,100),[.9,.1])
    np.testing.assert_allclose(s.update((0,0,100,100),[.1,.9]),[.5,.5])
    np.testing.assert_allclose(s.update((200,200,100,100),[.1,.9]),[.1,.9])
