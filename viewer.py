import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import trimesh
import numpy as np
import os

# ── CONFIG ────────────────────────────────────────────
MESH_FILES = [
    ("Front Face", r"E:\Buildscape\captures\20260607_200918_meshes\front_face.ply"),
    ("Right Side", r"E:\Buildscape\captures\20260607_200946_meshes\right_side.ply"),
    ("Left Side",  r"E:\Buildscape\captures\20260607_200958_meshes\left_side.ply"),
    ("Back",       r"E:\Buildscape\captures\20260607_201036_meshes\back.ply"),
]
PART_COLORS = [
    (0.22, 0.48, 0.85, 1.0),
    (0.85, 0.22, 0.22, 1.0),
    (0.22, 0.75, 0.45, 1.0),
    (0.85, 0.65, 0.10, 1.0),  # gold
]
DETACH_POSITIONS = [
    [-2.0,  1.2,  0.5],
    [ 2.0, -1.0,  0.5],
    [ 0.0,  0.5, -2.0],
    [ 0.0, -1.5,  2.0],
]

REST_OFFSETS = [
    [ 0.0,  0.15, 0.0],
    [ 0.0, -0.15, 0.0],
    [ 0.0,  0.0,  0.15],
    [ 0.0,  0.0, -0.15],
]
# ─────────────────────────────────────────────────────


class Part:
    def __init__(self, name, mesh_path, color):
        self.name         = name
        self.color        = color
        self.attached     = True
        self.selected     = False
        self.current_pos  = [0.0, 0.0, 0.0]
        self.target_pos   = [0.0, 0.0, 0.0]
        self.detach_pos   = [0.0, 0.0, 0.0]
        self.rotation     = 0.0
        self.vertices     = None
        self.faces        = None
        self.display_list = None
        self.load(mesh_path)

    def load(self, path):
        print(f"Loading {self.name} from {path}...")
        mesh = trimesh.load(path, force="mesh")

        # Centre and normalise
        mesh.vertices -= mesh.center_mass
        scale = np.max(np.abs(mesh.vertices))
        if scale > 0:
            mesh.vertices /= scale

        # Simplify heavy meshes
        if len(mesh.faces) > 5000:
            target = 1.0 - (5000 / len(mesh.faces))
            mesh = mesh.simplify_quadric_decimation(target)

        self.vertices = np.array(mesh.vertices, dtype=np.float32)
        self.faces    = np.array(mesh.faces,    dtype=np.int32)
        print(f"  {self.name}: {len(self.vertices)} verts, {len(self.faces)} faces")

    def build_display_list(self):
        self.display_list = glGenLists(1)
        glNewList(self.display_list, GL_COMPILE)
        glBegin(GL_TRIANGLES)
        for face in self.faces:
            for idx in face:
                glVertex3fv(self.vertices[idx])
        glEnd()
        glEndList()

    def update(self):
        for i in range(3):
            self.current_pos[i] += (self.target_pos[i] - self.current_pos[i]) * 0.08
        if not self.attached:
            self.rotation += 0.3

    def draw(self):
        if self.display_list is None:
            return
        glPushMatrix()
        glTranslatef(*self.current_pos)
        if not self.attached:
            glRotatef(self.rotation, 0, 1, 0)
        if self.selected:
            glColor4f(1.0, 1.0, 0.3, 1.0)
        else:
            glColor4f(*self.color)
        glCallList(self.display_list)
        if self.selected:
            glColor4f(1.0, 1.0, 1.0, 0.3)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glCallList(self.display_list)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glPopMatrix()

    def toggle_attach(self):
        self.attached = not self.attached
        if self.attached:
            self.target_pos = [0.0, 0.0, 0.0]
        else:
            self.target_pos = self.detach_pos[:]


def draw_hud(screen, parts, width, height):
    hud = pygame.Surface((220, 30 + len(parts) * 28 + 130), pygame.SRCALPHA)
    hud.fill((0, 0, 0, 140))

    font_title = pygame.font.SysFont("Arial", 13, bold=True)
    font_body  = pygame.font.SysFont("Arial", 13)

    title = font_title.render("JORDAN 1 — PARTS", True, (200, 200, 200))
    hud.blit(title, (10, 8))

    for i, part in enumerate(parts):
        y = 30 + i * 28
        color = (100, 255, 100) if part.attached else (255, 100, 100)
        if part.selected:
            color = (255, 255, 80)
        dot_color = tuple(int(c * 255) for c in part.color[:3])
        pygame.draw.circle(hud, dot_color, (14, y + 9), 6)
        status = "attached" if part.attached else "detached"
        label = font_body.render(f"{part.name}  [{status}]", True, color)
        hud.blit(label, (26, y))

    ctrl_y = 30 + len(parts) * 28 + 8
    controls = [
        "DRAG     orbit camera",
        "SCROLL   zoom",
        "CLICK    select part",
        "D        detach / attach",
        "R        reassemble all",
        "Q        quit",
    ]
    sep = font_title.render("─" * 22, True, (80, 80, 80))
    hud.blit(sep, (6, ctrl_y - 4))
    for i, line in enumerate(controls):
        txt = font_body.render(line, True, (180, 180, 180))
        hud.blit(txt, (10, ctrl_y + 8 + i * 18))

    screen.blit(hud, (10, 10))


def main():
    pygame.init()
    width, height = 1024, 720
    screen = pygame.display.set_mode(
        (width, height), DOUBLEBUF | OPENGL | RESIZABLE
    )
    pygame.display.set_caption("Buildscape — Jordan 1 Viewer")

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glClearColor(0.08, 0.08, 0.12, 1.0)

    glMatrixMode(GL_PROJECTION)
    gluPerspective(45, width / height, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)

    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, [5.0, 8.0, 5.0, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.3, 0.3, 0.3, 1.0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  [0.8, 0.8, 0.8, 1.0])
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    # Load parts after OpenGL context is ready
    parts = []
    for i, (name, path) in enumerate(MESH_FILES):
        if os.path.exists(path):
            p = Part(name, path, PART_COLORS[i])
            p.detach_pos = DETACH_POSITIONS[i]
            p.build_display_list()
            parts.append(p)
        else:
            print(f"WARNING: {path} not found")

    if not parts:
        print("No parts loaded — check your mesh paths")
        return

    print(f"\nLoaded {len(parts)} parts")
    print("Controls: drag=orbit, scroll=zoom, click=select, D=detach, R=reassemble, Q=quit")

    cam_theta  = 30.0
    cam_phi    = 20.0
    cam_dist   = 5.0
    dragging   = False
    last_mouse = (0, 0)
    selected   = None
    clock      = pygame.time.Clock()
    running    = True

    while running:
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == QUIT:
                running = False

            elif event.type == KEYDOWN:
                if event.key == K_q:
                    running = False
                elif event.key == K_d and selected is not None:
                    parts[selected].toggle_attach()
                elif event.key == K_r:
                    for p in parts:
                        p.attached = True
                        p.target_pos = [0.0, 0.0, 0.0]

            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                    if selected is None:
                        selected = 0
                    else:
                        parts[selected].selected = False
                        selected = (selected + 1) % len(parts)
                    parts[selected].selected = True
                elif event.button == 4:
                    cam_dist = max(2.0, cam_dist - 0.3)
                elif event.button == 5:
                    cam_dist = min(15.0, cam_dist + 0.3)

            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False

            elif event.type == MOUSEMOTION:
                if dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    cam_theta += dx * 0.4
                    cam_phi    = max(-89, min(89, cam_phi + dy * 0.4))
                    last_mouse = event.pos

            elif event.type == VIDEORESIZE:
                width, height = event.size
                glMatrixMode(GL_PROJECTION)
                glLoadIdentity()
                gluPerspective(45, width / height, 0.1, 100.0)
                glMatrixMode(GL_MODELVIEW)

        for part in parts:
            part.update()

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        theta_r = np.radians(cam_theta)
        phi_r   = np.radians(cam_phi)
        cam_x   = cam_dist * np.cos(phi_r) * np.sin(theta_r)
        cam_y   = cam_dist * np.sin(phi_r)
        cam_z   = cam_dist * np.cos(phi_r) * np.cos(theta_r)
        gluLookAt(cam_x, cam_y, cam_z, 0, 0, 0, 0, 1, 0)

        for part in parts:
            part.draw()

        # HUD overlay
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, width, height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        hud_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        hud_surface.fill((0, 0, 0, 0))
        draw_hud(hud_surface, parts, width, height)
        hud_data = pygame.image.tostring(hud_surface, "RGBA", True)
        glRasterPos2i(0, 0)
        glDrawPixels(width, height, GL_RGBA, GL_UNSIGNED_BYTE, hud_data)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()