"""Verify independent reflex latches across multiple GPU blocks."""
from embuddies.contact import ContactWorld
from embuddies.cuda_contact_audit import fixture
from grip_disturbance import PADS


def check():
    count = 257
    scene = fixture(.8)
    # Pad masks cross a 64-bit word boundary as well.
    for i in range(65):
        scene["bodies"][0]["parts"].append(dict(id=f"far{i}",kind="box",
            pos=[10+i,0,0],size=[.2,.2,.2],density=500))
    w = ContactWorld(scene,count,cuda=True)
    base = [[0,.019,.019]]*count
    high = [[0,.025,.025]]*count
    w.step(base,200,observe=False)
    snap = w.snapshot()
    original = w.observe()
    for side in (0,1):
        w.restore(snap)
        loaded = [(i+side)%2==0 for i in range(count)]
        pulse = [{"payload":[0,9,0,0,0,0]} if yes else {} for yes in loaded]
        result = w.tactile_reflex(PADS,base,high,8,5,threshold=.3,confirm=2,
                                  wrenches=pulse,window=(1,6))
        assert result["trigger_indices"] == [3 if yes else -1 for yes in loaded]
        rows = w.observe()
        assert rows[0]!=rows[1]
        assert all(row==rows[i%2] for i,row in enumerate(rows))
    w.restore(snap)
    pulse[-1] = {"payload":[0,0,0,0,0,1e10]}
    try:
        w.tactile_reflex(PADS,base,high,8,5,wrenches=pulse,window=(6,7))
    except RuntimeError:
        pass
    else:
        raise AssertionError("unstable final block was accepted")
    assert w.observe()==original
    w.tactile_reflex(PADS,base,high,2,5)
    live = w.observe()
    w.restore(snap)
    assert w.step(base,10)==live
    print("REFLEX_BLOCKS_OK",count)


if __name__=="__main__":
    check()
