# MeshGPU UI iteration 2: known-limits banner, diag mode warning, throughput ceiling, LM Studio one-click, tabs, quit
import asyncio, urllib.request
from playwright.async_api import async_playwright

URL = "http://127.0.0.1:7860/?t=testtoken1234567890"
SHOT = "/app/test_reports/pytest"
res = {}

def ok(name, cond, info=""):
    res[name] = bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" :: " + str(info) if info else ""))

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1920, "height": 1080})
        await ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin="http://127.0.0.1:7860")
        page = await ctx.new_page()
        errs, dialogs = [], []
        page.on("pageerror", lambda e: errs.append("pageerror: " + str(e)))
        page.on("console", lambda m: errs.append("console: " + m.text) if m.type == "error" else None)
        async def on_dialog(d):
            dialogs.append(d.message); await d.dismiss()
        page.on("dialog", on_dialog)
        await page.goto(URL); await page.wait_for_timeout(2000)

        # banner
        bn = page.get_by_test_id("known-limits-banner")
        txt = await bn.inner_text()
        ok("banner visible", await bn.is_visible())
        ok("banner mentions keywords", all(k in txt for k in ["deploy-node", "owner-control", "plugin OpenAI"]), txt[:80])
        bb = await bn.bounding_box(); tb = await page.get_by_test_id("main-tabs").bounding_box()
        ok("banner above tabs", bb["y"] < tb["y"])
        bcol = await bn.evaluate("e=>getComputedStyle(e).borderLeftColor")
        ok("banner red border", bcol.startswith("rgb(229, 83, 75"), bcol)
        await page.screenshot(path=f"{SHOT}/it2_banner.jpg", quality=40, type="jpeg")

        # config tab mode
        await page.get_by_test_id("tab-config").click(); await page.wait_for_timeout(400)
        first = await page.eval_on_selector("#f-mode", "s=>s.options[0].text")
        ok("first option e-GPU", first.startswith("e-GPU — couches calculées sur le nœud"), first)
        ok("current value remote", await page.input_value("#f-mode") == "remote")
        w = page.get_by_test_id("local-diagnostic-warning")
        ok("warning hidden in remote", not await w.is_visible())
        ok("remote box visible in remote", await page.is_visible("#remote-box"))
        await page.select_option("#f-mode", "local"); await page.wait_for_timeout(300)
        ok("warning visible in local", await w.is_visible())
        wbg = await w.evaluate("e=>getComputedStyle(e).backgroundColor")
        ok("warning red bg", wbg == "rgb(229, 83, 75)", wbg)
        ok("remote box hidden in local", not await page.is_visible("#remote-box"))
        await page.screenshot(path=f"{SHOT}/it2_local.jpg", quality=40, type="jpeg")
        await page.select_option("#f-mode", "remote"); await page.wait_for_timeout(300)
        ok("warning hidden back", not await w.is_visible())
        ok("remote box back", await page.is_visible("#remote-box"))

        # engine
        await page.get_by_test_id("tab-engine").click(); await page.wait_for_timeout(500)
        c = page.get_by_test_id("throughput-ceiling")
        ok("ceiling visible", await c.is_visible(), await c.inner_text())

        # lmstudio
        await page.get_by_test_id("tab-lmstudio").click(); await page.wait_for_timeout(400)
        btn = page.get_by_test_id("lmstudio-oneclick-button")
        ok("oneclick visible", await btn.is_visible())
        await btn.click(); await page.wait_for_timeout(600)
        t = await page.get_by_test_id("toast").inner_text()
        ok("oneclick toast or prompt", "Configuration LM Studio copiée" in t or dialogs, f"toast={t} dialogs={dialogs}")
        try:
            clip = await page.evaluate("navigator.clipboard.readText()")
            print("CLIPBOARD:", repr(clip))
        except Exception as e:
            print("clip read fail", e)
        await page.screenshot(path=f"{SHOT}/it2_lm.jpg", quality=40, type="jpeg")

        # all tabs
        for tab in ["prereq", "config", "engine", "mesh", "lmstudio", "logs"]:
            await page.get_by_test_id(f"tab-{tab}").click(); await page.wait_for_timeout(300)
            ok(f"tab {tab} active", await page.is_visible(f"#tab-{tab}"))

        # mobile banner check
        await page.set_viewport_size({"width": 390, "height": 844}); await page.wait_for_timeout(300)
        await page.screenshot(path=f"{SHOT}/it2_mobile.jpg", quality=40, type="jpeg")
        await page.set_viewport_size({"width": 1920, "height": 1080})

        ok("no console errors (pre-quit)", not errs, errs)

        # quit LAST
        await page.get_by_test_id("quit-button").click(); await page.wait_for_timeout(2500)
        body = await page.inner_text("body")
        ok("closed page shown", "MeshGPU est fermé" in body, body[:80])
        await page.screenshot(path=f"{SHOT}/it2_quit.jpg", quality=40, type="jpeg")
        await page.wait_for_timeout(1500)
        try:
            urllib.request.urlopen(URL, timeout=3); down = False
        except Exception as e:
            down = True; print("after quit:", e)
        ok("server stopped", down)
        print("errors after quit:", errs)
        await b.close()
    print("TOTAL", sum(res.values()), "/", len(res))

asyncio.run(main())
