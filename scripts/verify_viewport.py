"""Optional browser regression. Requires Playwright and Edge or bundled Chromium."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import socket
import time
import uvicorn
from playwright.sync_api import sync_playwright
from embuddies.studio import create
from embuddies.cuda_contact_audit import box


def test(out):
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as root, socket.socket() as sock, sync_playwright() as pw:
        sock.bind(("127.0.0.1",0))
        url="http://127.0.0.1:"+str(sock.getsockname()[1])
        server=uvicorn.Server(uvicorn.Config(create(root,runtime="rust"),log_level="error"))
        thread=Thread(target=server.run,kwargs=dict(sockets=[sock]),daemon=True)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        assert server.started
        browser=pw.chromium.launch(channel="msedge" if sys.platform=="win32" else None,headless=True)
        try:
            page=browser.new_page(viewport=dict(width=1510,height=900))
            page.set_default_timeout(10000)
            errors=[]
            urls=[]
            page.on("pageerror",lambda error: errors.append(str(error)))
            page.on("request",lambda req: urls.append(req.url))
            api=page.request
            def state():
                return api.get(url+"/state").json()
            s=state()
            probe=box("fixture",[0,0,.25],[.16,.16,.16],joint=dict(type="free"))
            probe["parts"]=[dict(id="block",kind="bevel",source=dict(kind="box",size=[.16]*3),
                radius=.025,segments=4,finish="satin",rgba=[.48,.65,.82,1])]
            r=api.post(url+"/action/json?key="+s["key"],headers={"X-Studio":s["nonce"]},
                       data=dict(dt=.001,bodies=[box("base",[0,0,-.02],[1,1,.04]),probe]))
            assert r.ok,r.text()
            key=state()["key"]
            page.goto(url)
            def ready():
                for _ in range(150):
                    if page.evaluate("() => document.querySelector('#render').naturalWidth>0 && !pending && !busy"):
                        return
                    page.wait_for_timeout(80)
                raise AssertionError("viewport did not settle")
            ready()
            assert not any(x.endswith(("/three.js","/viewport.js")) for x in urls)
            rect=page.locator("#render").bounding_box()
            x,y=rect['x']+rect['width']/2,rect['y']+rect['height']/2
            page.mouse.click(x,y)
            page.wait_for_selector('[data-part="block"].chosen',state='attached')
            ready()
            page.locator('#moveAxis').select_option('x')
            def drag():
                page.keyboard.down('Shift')
                page.mouse.move(x,y)
                page.mouse.down()
                page.mouse.move(x+84,y+5,steps=8)
                page.mouse.up()
                page.keyboard.up('Shift')
                page.wait_for_selector('#commitMove:enabled')
                ready()
                assert state()["key"]==key
            drag()
            page.screenshot(path=str(out/'preview.png'))
            page.keyboard.press("Escape")
            ready()
            assert page.locator('#moveReview').is_hidden()
            drag()
            page.locator('#commitMove').click()
            page.locator("#commitMove").wait_for(state="hidden")
            ready()
            pos=state()["bodies"][1]["pos"]
            assert abs(pos[0])>.05 and abs(pos[0]*100-round(pos[0]*100))<1e-6 and pos[1:]==[0,.25],pos
            page.locator("#quality").click()
            ready()
            page.screenshot(path=str(out/'moved.png'))
            page.locator('#history').select_option(key)
            ready()
            assert state()["bodies"][1]["pos"]==[0,0,.25]
            assert not errors,errors
            print("NATIVE_VIEWPORT_OK",pos)
        except Exception:
            print(errors,urls[-6:],page.locator('#message').text_content())
            page.screenshot(path=str(out/'failed.png'))
            raise
        finally:
            browser.close()
            server.should_exit=True
            thread.join(5)


if __name__=="__main__":
    test(Path(sys.argv[1]))
