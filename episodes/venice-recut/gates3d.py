"""The gates in 3D (Blender 4.5 or bpy). Seen from the sea side at first light: the row comes up, one wall.
blender -b -P gates3d.py -- --stills OUT f f f [scale spp] | -- --part i n OUT scale spp      frames are at 30 fps
Drawn from the published design: 20 m wide steel boxes, hinged at the sea bed on the sea side, leaning towards the lagoon when raised."""
import bpy, math, sys, os, random
import numpy as np
from mathutils import Vector
A = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
# seconds within the clip: camera under water with the gates lying flat, then they rise, then the camera comes up and over the wall
CLIP = float(os.environ.get("CLIP", 32)); FPS = 30; NG = 21; GW, GL, GT, DEPTH = 20.0, 21.0, 3.6, 11.0
UP0 = float(os.environ.get("UP0", 18.0)); UP1 = float(os.environ.get("UP1", 28.6))
sm = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1, max(0, x)))

bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; C = bpy.context.collection
S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.use_denoising = True; S.cycles.max_bounces = 7; S.cycles.transmission_bounces = 6; S.cycles.transparent_max_bounces = 6; S.cycles.caustics_refractive = False; S.cycles.caustics_reflective = False
S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .03; S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"; S.view_settings.exposure = .15
S.render.resolution_x, S.render.resolution_y = 1920, 1080; S.render.use_persistent_data = True; S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 96

def mat(name, col, rough=.5, metal=0., emit=None, es=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit: b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = es
    return m
def box(name, size, m, bev=0.):
    bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object; o.name = name; o.scale = size; bpy.ops.object.transform_apply(scale=True); o.data.materials.append(m)
    if bev: q = o.modifiers.new("b", "BEVEL"); q.width = bev; q.segments = 3
    return o

# ── the gates: a hollow box on a hinge, lying back in its housing until air is let in ──
YEL = mat("yellow", (.86, .50, .05), .38, .1); n = YEL.node_tree; b = n.nodes["Principled BSDF"]
tx = n.nodes.new("ShaderNodeTexNoise"); tx.inputs["Scale"].default_value = .28; tx.inputs["Detail"].default_value = 5; tc = n.nodes.new("ShaderNodeTexCoord"); n.links.new(tc.outputs["Object"], tx.inputs["Vector"])
rp = n.nodes.new("ShaderNodeValToRGB"); rp.color_ramp.elements[0].position = .32; rp.color_ramp.elements[0].color = (.66, .27, .015, 1); rp.color_ramp.elements[1].position = .56; rp.color_ramp.elements[1].color = (.95, .46, .015, 1); n.links.new(tx.outputs["Fac"], rp.inputs["Fac"]); n.links.new(rp.outputs["Color"], b.inputs["Base Color"])
CON = mat("concrete", (.23, .27, .29), .85); STEEL = mat("steel", (.05, .06, .07), .4, .7); GATE = []
for i in range(NG):
    e = bpy.data.objects.new(f"hinge{i}", None); C.objects.link(e); e.location = ((i - NG // 2) * GW, 0, -DEPTH + 1.2)
    g = box(f"gate{i}", (GW - .35, GL, GT), YEL, .35); g.parent = e; g.location = (0, GL / 2, 0)
    for k in range(5): r = box("rib", (.28, GL - 1.4, .22), YEL); r.parent = e; r.location = ((k - 2) * GW / 5.2, GL / 2, GT / 2 + .1)
    for k in range(4): r = box("rib", (GW - 1.2, .28, .22), YEL); r.parent = e; r.location = (0, 2.4 + k * (GL - 4.8) / 3, GT / 2 + .1)
    for k in (-1, 1): h = box("lug", (1.1, 2.0, 1.7), STEEL, .1); h.parent = e; h.location = (k * GW * .32, .3, 0)
    GATE.append(e)
box("sill", (NG * GW + 60, 9, 5), CON).location = (0, -5.2, -DEPTH - 1.4); box("tray", (NG * GW + 60, GL + 3, 1), CON).location = (0, GL / 2 + 1, -DEPTH - 2.6); box("lip", (NG * GW + 60, 6, 4.6), CON).location = (0, GL + 5.4, -DEPTH - 1.2)

# ── the sea bed ──
SAND = mat("sand", (.20, .19, .14), .95); n = SAND.node_tree; tx = n.nodes.new("ShaderNodeTexNoise"); tx.inputs["Scale"].default_value = .35; tx.inputs["Detail"].default_value = 10; bp = n.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .8; bp.inputs["Distance"].default_value = 1.; tc = n.nodes.new("ShaderNodeTexCoord"); n.links.new(tc.outputs["Object"], tx.inputs["Vector"]); n.links.new(tx.outputs["Fac"], bp.inputs["Height"]); n.links.new(bp.outputs["Normal"], n.nodes["Principled BSDF"].inputs["Normal"])
for y0, y1 in ((-900, -9), (GL + 8, 900)): o = box("bed", (2400, y1 - y0, 2), SAND); o.location = (0, (y0 + y1) / 2, -DEPTH - .2)

# ── water: two sheets, the open sea higher than the lagoon once the wall is up ──
WAT = bpy.data.materials.new("water"); WAT.use_nodes = True; n = WAT.node_tree; n.nodes.clear(); out = n.nodes.new("ShaderNodeOutputMaterial"); gl = n.nodes.new("ShaderNodeBsdfGlass"); gl.inputs["IOR"].default_value = 1.33; gl.inputs["Roughness"].default_value = .02; gl.inputs["Color"].default_value = (.80, .95, .95, 1); lp = n.nodes.new("ShaderNodeLightPath"); tr = n.nodes.new("ShaderNodeBsdfTransparent"); tr.inputs["Color"].default_value = (.70, .93, .95, 1); mx = n.nodes.new("ShaderNodeMixShader"); n.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0]); n.links.new(gl.outputs[0], mx.inputs[1]); n.links.new(tr.outputs[0], mx.inputs[2]); n.links.new(mx.outputs[0], out.inputs["Surface"])
def sea(name, y0, y1, seed, amp):
    bpy.ops.mesh.primitive_plane_add(size=1); o = bpy.context.object; o.name = name; q = o.modifiers.new("o", "OCEAN"); q.geometry_mode = "GENERATE"; q.repeat_x = 3; q.repeat_y = 1; q.resolution = 14; q.viewport_resolution = 14; q.spatial_size = int(y1 - y0); q.wave_scale = amp; q.choppiness = 1.1; q.wind_velocity = 7; q.wave_scale_min = .02; q.random_seed = seed; q.size = 1; o.data.materials.append(WAT)
    o.location = (-(y1 - y0) * 1.0, (y0 + y1) / 2, 0); bpy.ops.object.shade_smooth(); return o, q
SEA_, LAG = sea("sea", -300, 11.0, 8, 1.35), sea("lagoon", 8.2, 308.2, 3, .38)      # the hinge is on the sea side, so the gate leans towards the lagoon

FAR = mat("far", (.012, .03, .07), .12); n = FAR.node_tree; tx = n.nodes.new("ShaderNodeTexNoise"); tx.inputs["Scale"].default_value = .22; tx.inputs["Detail"].default_value = 6; bp = n.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .5; bp.inputs["Distance"].default_value = 1.; tc = n.nodes.new("ShaderNodeTexCoord"); n.links.new(tc.outputs["Object"], tx.inputs["Vector"]); n.links.new(tx.outputs["Fac"], bp.inputs["Height"]); n.links.new(bp.outputs["Normal"], n.nodes["Principled BSDF"].inputs["Normal"])
for cx, cy, wx, wy in ((0, 2280, 9000, 3990), (0, -2270, 9000, 3990), (2430, 5, 4020, 600), (-2430, 5, 4020, 600)): bpy.ops.mesh.primitive_plane_add(size=1); o = bpy.context.object; o.scale = (wx, wy, 1); bpy.ops.object.transform_apply(scale=True); o.location = (cx, cy, -1.35 if cy > 0 else -.3); o.data.materials.append(FAR)

# ── murk under water, haze above ──
def vol(name, z0, z1, col, den, ani):
    m = bpy.data.materials.new(name); m.use_nodes = True; n = m.node_tree; n.nodes.clear(); o = n.nodes.new("ShaderNodeOutputMaterial"); v = n.nodes.new("ShaderNodeVolumePrincipled"); v.inputs["Color"].default_value = (*col, 1); v.inputs["Density"].default_value = den; v.inputs["Anisotropy"].default_value = ani; v.inputs["Emission Color"].default_value = (.02, .34, .58, 1); v.inputs["Emission Strength"].default_value = .0042; n.links.new(v.outputs[0], o.inputs["Volume"]); b = box(name, (860, 590, z1 - z0), m); b.location = (0, 5, (z0 + z1) / 2); return b
MURK = vol("murk", -DEPTH - 4, -2.0, (.10, .52, .58), .022, .35)

# ── evening light ──
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; n = w.node_tree; bgd = n.nodes["Background"]; sky = n.nodes.new("ShaderNodeTexGradient"); co = n.nodes.new("ShaderNodeTexCoord"); sep = n.nodes.new("ShaderNodeSeparateXYZ"); rp = n.nodes.new("ShaderNodeValToRGB"); n.links.new(co.outputs["Generated"], sep.inputs[0]); n.links.new(sep.outputs["Z"], rp.inputs["Fac"]); n.links.new(rp.outputs["Color"], bgd.inputs["Color"])
cr = rp.color_ramp; cr.elements[0].position = 0; cr.elements[0].color = (1.0, .52, .30, 1); cr.elements[1].position = .75; cr.elements[1].color = (.045, .085, .26, 1)
for p, c in ((.06, (.98, .50, .40, 1)), (.16, (.62, .36, .52, 1)), (.34, (.20, .22, .50, 1))): e = cr.elements.new(p); e.color = c
bgd.inputs["Strength"].default_value = 1.25
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.4; sun.color = (1, .66, .42); sun.angle = .06; so = bpy.data.objects.new("sun", sun); C.objects.link(so); so.visible_glossy = so.visible_transmission = False; so.rotation_euler = (math.radians(66), 0, math.radians(148))
top = bpy.data.lights.new("top", "SUN"); top.energy = 1.5; top.color = (.55, .80, 1); top.angle = .5; to = bpy.data.objects.new("top", top); C.objects.link(to); to.visible_glossy = to.visible_transmission = False; to.rotation_euler = (math.radians(14), 0, 0)

cam = bpy.data.cameras.new("c"); co_ = bpy.data.objects.new("c", cam); C.objects.link(co_); S.camera = co_; cam.sensor_width = 36; cam.clip_end = 3000; tgt = bpy.data.objects.new("t", None); C.objects.link(tgt); k = co_.constraints.new("TRACK_TO"); k.target = tgt; k.track_axis = "TRACK_NEGATIVE_Z"; k.up_axis = "UP_Y"
KEY = [(0, (-60, -17, -4.4), (10, 10, -10.5), 22), (.50, (-34, -25, -4.8), (20, 12, -8.6), 22), (.68, (-22, -50, 3.2), (24, 6, .0), 26), (.84, (-52, -66, 9.5), (30, 6, 1.0), 27), (1.0, (-96, -74, 19), (42, 6, 1.0), 28)]
def path(u):
    ts = [q[0] for q in KEY]; F = lambda j, v: np.interp(0, [0], [0]); from_ = np.array([list(q[1]) + list(q[2]) + [q[3]] for q in KEY], float)
    # Catmull-Rom through the keys, so the camera never stops or kinks
    i = min(max(int(np.searchsorted(ts, u, "right") - 1), 0), len(ts) - 2); h = ts[i + 1] - ts[i]; x = (u - ts[i]) / h; m = lambda j: (from_[min(j + 1, len(ts) - 1)] - from_[max(j - 1, 0)]) / (ts[min(j + 1, len(ts) - 1)] - ts[max(j - 1, 0)])
    return (2 * x ** 3 - 3 * x * x + 1) * from_[i] + (x ** 3 - 2 * x * x + x) * h * m(i) + (-2 * x ** 3 + 3 * x * x) * from_[i + 1] + (x ** 3 - x * x) * h * m(i + 1)
BUB = mat("bubble", (.75, .95, 1), .1, 0, (.6, .95, 1), .5); random.seed(4); bub = []
me = bpy.data.meshes.new("bm");
import bmesh
bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1); bm.to_mesh(me); bm.free(); me.materials.append(BUB)
for i in range(700): o = bpy.data.objects.new("bb", me); C.objects.link(o); bub.append((o, random.randrange(NG), random.uniform(-8, 8), random.uniform(.5, GL), random.random(), random.uniform(.05, .17)))
def setup(f):
    t = f / FPS; u = t / CLIP; rise = []
    for i, e in enumerate(GATE):
        d = abs(i - NG // 2 - 1) * .32; q = sm((t - UP0 - d) / (UP1 - UP0 - 3.3)); a = 46 * q + (1.3 * math.sin(t * .9 + i * .8) + .7 * math.sin(t * 1.7 + i * 1.9)) * sm((q - .75) * 4); e.rotation_euler = (math.radians(a), 0, 0); rise.append(q)
    for (o, q), k in ((LAG, .8), (SEA_, 1.0)): q.time = 4 + t * k
    d = sm((t - UP1 + 1) / 7); SEA_[0].location.z = .75 * d; LAG[0].location.z = -.95 - .2 * d
    for o, g, x, y, ph, r in bub:
        on = sm((t - UP0 + 1.8) / 1.5) * (1 - sm((t - UP1 + 1.5) / 2)); z = ((t * .34 + ph) % 1); a = GATE[g].rotation_euler[0]; bz = -DEPTH + 1.5 + y * math.sin(a) + GT * .5; h = -.7 - bz; o.location = (GATE[g].location.x + x + .5 * math.sin(6 * z + ph * 9), y * math.cos(a) + .4 * math.cos(5 * z + ph * 7), bz + h * z); s = r * on * (1 if h > .5 else 0) * (.6 + .7 * z); o.scale = (s, s, s); o.hide_render = s < .01
    p = path(min(1, max(0, u))); co_.location = p[:3]; tgt.location = p[3:6]; cam.lens = p[6]
def rend(f, path_): setup(f); S.frame_set(int(f)); setup(f); S.render.filepath = path_; bpy.ops.render.render(write_still=True)
if A and A[0] == "--stills":
    sc = [a for a in A if a.startswith("s=")]; S.render.resolution_percentage = int(sc[0][2:]) if sc else 40; sp = [a for a in A if a.startswith("p=")]; S.cycles.samples = int(sp[0][2:]) if sp else 16; os.makedirs(A[1], exist_ok=True)
    for a in A[2:]:
        if "=" not in a: rend(float(a), os.path.abspath(f"{A[1]}/g{int(float(a)):04d}.jpg"))
elif A and A[0] == "--part":
    i, n, out = int(A[1]), int(A[2]), A[3]; S.render.resolution_percentage = int(A[4]); S.cycles.samples = int(A[5]); os.makedirs(out, exist_ok=True)
    for f in range(i, int(CLIP * FPS), n):
        if not os.path.exists(f"{out}/g{f:04d}.jpg"): rend(f, os.path.abspath(f"{out}/g{f:04d}.jpg")); print("done", f, flush=True)
