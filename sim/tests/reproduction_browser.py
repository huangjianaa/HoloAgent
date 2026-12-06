#!/usr/bin/env python3
"""Check the Flyfield workbench in headless Chrome against a real simulation."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_url')
    parser.add_argument('output', type=Path)
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    parser.add_argument('--renderer', choices=('spark', 'preview', 'legacy-points'))
    parser.add_argument('--stall-ply', action='store_true', help='Simulate the full scene hanging after download')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.chrome, headless=True,
            args=['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader',
                  '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1080})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('console', lambda event: errors.append(event.text) if event.type == 'error' else None)
        if args.stall_ply:
            page.route('**/spark.module.min.js', lambda route: route.fulfill(
                content_type='text/javascript', body='''
                export class SparkRenderer {}
                export class SplatMesh {
                    constructor({onProgress}) {
                        onProgress({lengthComputable: true, loaded: 100, total: 100});
                        this.initialized = new Promise(() => {});
                    }
                }
                '''))
        page.goto(args.base_url, wait_until='domcontentloaded')
        try:
            if args.stall_ply:
                page.wait_for_selector('#scene[data-scene-load="decode"][data-scene-renderer="preview"][data-rendered="true"]')
                loading = page.locator('#scene-loading')
                assert '正在解析' in loading.inner_text() and '100%' not in loading.inner_text()
                assert 'compact' in loading.get_attribute('class').split()
                page.locator('button[data-view="map"]').click()
                page.wait_for_function("document.querySelector('#geometry-map').width !== 300")
                assert page.locator('#geometry-map').is_visible() and loading.is_hidden()
                page.locator('button[data-view="rgb"]').click()
                page.wait_for_selector('#scene[data-scene-load="slow"][data-scene-renderer="preview"]')
                assert '当前显示3DGS 预览' in loading.inner_text()
                assert page.locator('#scene-error').is_hidden()
                page.screenshot(path=args.output / 'preview.png')
                assert not errors, errors
                print(json.dumps({'scene_renderer': 'preview', 'phase': 'slow', 'map_available': True}))
                return
            page.wait_for_selector('#scene[data-scene-load="ready"]', timeout=90000)
            page.wait_for_function("document.querySelector('#scene').dataset.rendered === 'true'", timeout=60000)
            state = page.request.get(args.base_url + '/api/sim/state').json()
            assert state['camera']['connected'] and state['nav_ready']
            scene_renderer = page.locator('#scene').get_attribute('data-scene-renderer')
            if args.renderer:
                assert scene_renderer == args.renderer
            if scene_renderer == 'spark':
                model = page.request.get(args.base_url + '/api/sim/scene').json()
                assert int(page.locator('#scene').get_attribute('data-source-gaussians')) == model['gaussians']['source_count']
                assert int(page.locator('#scene').get_attribute('data-active-gaussians')) > 0
            for mode in ('rgb', 'points', 'robot', 'map') * 5:
                button = page.locator(f'button[data-view={mode}]')
                button.dispatch_event('click')
                assert page.locator('#scene').get_attribute('data-view') == mode
                file = args.output / f'{mode}.png'
                if file.exists():
                    continue
                if mode == 'robot':
                    page.wait_for_function("document.querySelector('#ply-camera-image').naturalWidth > 0")
                    if state['camera'].get('depth_mode'):
                        page.wait_for_function("document.querySelector('#ply-depth-image').naturalWidth > 0")
                    else:
                        assert page.locator('#ply-depth-image').is_hidden()
                        assert page.locator('#ply-depth-image').get_attribute('src') is None
                if mode == 'map':
                    page.wait_for_function("document.querySelector('#geometry-map').width !== 300")
                page.wait_for_timeout(350)
                if mode == 'rgb' and scene_renderer == 'spark':
                    # Wait for the first non-blank compositor output. Spark can
                    # report an active sort before Chromium displays that frame.
                    bounds = page.locator('#scene').bounding_box()
                    x, y = bounds['x'], bounds['y']
                    w, h = bounds['width'], bounds['height']
                    region = (int(x+.07*w), int(y+.20*h), int(x+.34*w), int(y+.45*h))
                    for _ in range(6):
                        png = page.screenshot(full_page=True, timeout=60000)
                        crop = Image.open(BytesIO(png)).convert('RGB').crop(region)
                        luminance = crop.convert('L')
                        visible = sum(luminance.histogram()[52:])/(crop.width*crop.height)
                        if visible > .35 and max(ImageStat.Stat(crop).stddev) > 8:
                            file.write_bytes(png)
                            break
                        page.wait_for_timeout(800)
                    else:
                        raise AssertionError('Spark loaded the PLY, but the scene remained blank')
                else:
                    page.screenshot(path=file, full_page=True, timeout=60000)
            current = page.request.get(args.base_url + '/api/sim/state').json()
            assert state['camera'].get('episode_id') == current['camera'].get('episode_id')
            assert page.locator('[data-waypoint]').count() == 0
            assert page.locator('#scene-error').is_hidden()
            state = page.request.get(args.base_url + '/api/sim/state').json()
            info = {'switches': 20, 'scene_renderer': scene_renderer, 'camera_ms': state['camera'].get('render_ms'),
                    'last_webgl_cpu_submit_ms': page.locator('#scene').get_attribute('data-frame-ms')}
            if not page.locator('#evidence').is_hidden():
                page.locator('#evidence summary').dispatch_event('click')
                page.screenshot(path=args.output / 'evidence.png', full_page=True)
            print(json.dumps(info), flush=True)
        finally:
            browser.close()
        assert not errors, errors


if __name__ == '__main__':
    main()
