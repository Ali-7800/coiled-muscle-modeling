import os

from mesh_pyelastica import SceneRod
from svt import Scene


def build_muscle_scene(rendering_dict_list, muscle_length, direction, normal):
    """Build an SVT scene of the muscle fibers, viewed from the side.

    Parameters
    ----------
    rendering_dict_list : list
        The rendering dictionary of each fiber, as recorded by MuscleRodCallBack.
    muscle_length : float
        Length used to place the camera and the light.
    direction, normal : numpy.ndarray
        Unit vectors along the muscle and towards the camera.
    """
    first_frame = rendering_dict_list[0]["position"][0]
    center = 0.5 * (first_frame[..., 0] + first_frame[..., -1])
    eye = center + 4 * muscle_length * normal

    scene = Scene()
    scene.add_camera(
        "side",
        location=eye.tolist(),
        angle=40,
        look_at=center.tolist(),
        sky=direction.tolist(),
    )
    scene.add_light(
        location=(eye + 4 * muscle_length * direction).tolist(), color=[1, 1, 1]
    )
    for i, rendering_dict in enumerate(rendering_dict_list):
        scene.append(SceneRod("fiber_{0}".format(i), rendering_dict))
    return scene


def save_muscle_scene(scene, times, folder, name, interactive, povray):
    """Save a scene to `folder`.

    `interactive` writes a page that plays in a browser. `povray` writes the
    scene to a file that `svt.Scene.load` opens, for rendering with POV-Ray.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if interactive:
        scene.render_interactive(path, times)
    if povray:
        scene.export(path)
