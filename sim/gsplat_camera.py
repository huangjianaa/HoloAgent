"""Isolated CUDA rasterizer and one-request-at-a-time ROS camera client."""

import argparse
import socket
import socketserver
import struct
from pathlib import Path

import numpy as np

from gaussian_render import FAR, NEAR, camera_transforms, decode_gaussians
from ply_projection import CX, CY, FX, FY, HEIGHT, WIDTH

VIEW = struct.Struct('<16f')
COUNT = struct.Struct('<I')
PIXELS = WIDTH * HEIGHT


class GsplatCamera:
    backend = 'gsplat_cuda'
    depth_mode = 'optical_z_expected_alpha_0.5'

    def __init__(self, socket_path, count):
        self.socket_path = str(socket_path)
        self.count = count

    def render(self, pose):
        base, optical = camera_transforms(pose)
        world_to_camera = np.linalg.inv(optical).astype('<f4')
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(4)
            stream.connect(self.socket_path)
            stream.sendall(world_to_camera.tobytes())
            with stream.makefile('rb') as reply:
                header = reply.read(COUNT.size)
                rgb_bytes, depth_bytes = reply.read(PIXELS*3), reply.read(PIXELS*4)
        if (len(header), len(rgb_bytes), len(depth_bytes)) != (COUNT.size, PIXELS*3, PIXELS*4):
            raise OSError('Incomplete gsplat RGB-D frame')
        count = COUNT.unpack(header)[0]
        rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        depth = np.frombuffer(depth_bytes, dtype='<f4').reshape(HEIGHT, WIDTH)
        return rgb, depth, count, base, optical


class GsplatRasterizer:
    def __init__(self, path):
        import torch
        from gsplat import rasterization
        from scene import _read_3dgs_ply

        if not torch.cuda.is_available():
            raise RuntimeError('The gsplat backend needs an accessible CUDA device')
        self.torch = torch
        self.rasterize = rasterization
        records, vertices = _read_3dgs_ply(path)
        gaussians = [torch.empty((vertices, *dims), device='cuda')
                     for dims in [(3,), (4,), (3,), (3,), ()]]
        count = 0
        for start in range(0, vertices, 100_000):
            arrays = decode_gaussians(records[start:start+100_000])
            end = count + len(arrays[0])
            for buffer, arr in zip(gaussians, arrays):
                buffer[count:end].copy_(torch.from_numpy(arr))
            count = end
        if not count:
            raise ValueError('PLY has no finite Gaussians')
        self.gaussians = [buffer[:count] for buffer in gaussians]
        self.count = count
        # gsplat samples at half-integer raster coordinates. The ROS camera
        # contract uses integer coordinates at the centres of the same pixels.
        self.intrinsics = torch.tensor(
            [[[FX, 0, CX+.5], [0, FY, CY+.5], [0, 0, 1]]], device='cuda')
        self.background = torch.full((1, 3), .08, device='cuda')

    def render(self, matrix):
        torch = self.torch
        with torch.inference_mode():
            view = torch.as_tensor(matrix, dtype=torch.float32, device='cuda')
            points = self.gaussians[0]
            # Match the CPU renderer's generous frustum guard band. Near-plane,
            # far off-axis outliers otherwise dominate this particular scan.
            x, y, z = (points @ view[:3, :3].T + view[:3, 3]).T
            visible = ((z >= NEAR) & (z <= FAR)
                       & (x.abs()*FX <= .75*WIDTH*z) & (y.abs()*FY <= .75*HEIGHT*z))
            subset = visible.nonzero().flatten()
            if not len(subset):
                rgb = np.full((HEIGHT, WIDTH, 3), 20, dtype=np.uint8)
                return rgb, np.full((HEIGHT, WIDTH), np.nan, dtype='<f4'), 0
            means, quats, scales, colors, opacities = (buffer[subset] for buffer in self.gaussians)
            colors, alpha, meta = self.rasterize(
                means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                viewmats=view[None], Ks=self.intrinsics, width=WIDTH, height=HEIGHT, near_plane=NEAR,
                far_plane=FAR, packed=True, render_mode='RGB+ED')
            composite = colors[0, :, :, :3]+(1-alpha[0])*self.background
            rgb = (composite.clamp(0, 1)*255).round().to(torch.uint8).contiguous().cpu().numpy()
            depth = colors[0, :, :, 3]
            valid = (alpha[0, :, :, 0] >= .5) & torch.isfinite(depth) & (depth >= NEAR) & (depth <= FAR)
            depth = depth.masked_fill(~valid, float('nan')).contiguous().cpu().numpy().astype('<f4', copy=False)
            return rgb, depth, int(meta['gaussian_ids'].numel())


class CameraRequest(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(4)
        packet = self.rfile.read(VIEW.size)
        if len(packet) != VIEW.size:
            return
        matrix = np.asarray(VIEW.unpack(packet), dtype=np.float32).reshape(4, 4)
        if not np.isfinite(matrix).all():
            return
        rgb, depth, count = self.server.renderer.render(matrix)
        self.wfile.write(COUNT.pack(count))
        self.wfile.write(rgb.tobytes())
        self.wfile.write(depth.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('socket', type=Path)
    args = parser.parse_args()
    renderer = GsplatRasterizer(args.scene)
    with socketserver.UnixStreamServer(str(args.socket), CameraRequest) as server:
        args.socket.chmod(0o600)
        server.renderer = renderer
        print(f'gsplat CUDA ready: {renderer.count} Gaussians', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
