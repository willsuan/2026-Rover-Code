"""Optional, synthetic MuJoCo mechanical models. No motor interface."""

from .arm import Model


def xml(arm: Model, offset: float = 0.0, dt: float = 0.002) -> str:
    if arm.axes != 5 or any(arm.zero):
        raise ValueError("unbiased five-axis reference only")
    return f"""<mujoco model="virtual_key">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt}" integrator="implicitfast" solver="Newton" tolerance="1e-10"/>
  <default>
    <joint type="hinge" damping=".10" armature=".008"/>
    <geom contype="0" conaffinity="0" type="capsule" rgba=".25 .35 .45 1"/>
  </default>
  <worldbody>
    <body name="turret" pos="0 0 {arm.height}">
      <joint name="yaw" axis="0 0 1"/>
      <geom type="cylinder" size=".065 .03" pos="0 0 -.045" mass=".7"/>
      <body name="upper">
        <joint name="shoulder" axis="0 -1 0"/>
        <geom fromto="0 0 0 {arm.upper} 0 0" size=".024" mass=".55"/>
        <body name="forearm" pos="{arm.upper} 0 0">
          <joint name="elbow" axis="0 -1 0"/>
          <geom fromto="0 0 0 {arm.lower} 0 0" size=".021" mass=".45"/>
          <body name="wrist" pos="{arm.lower} 0 0">
            <joint name="pitch" axis="0 -1 0"/>
            <geom type="sphere" size=".022" mass=".115"/>
            <body name="probe">
              <joint name="roll" axis="1 0 0"/>
              <geom fromto="0 0 0 {arm.tool} 0 0" size=".003" mass=".085"/>
              <geom type="sphere" size=".004" pos="{arm.tool} 0 0" mass=".01"
                    name="finger" contype="1" conaffinity="2" solref=".006 1"/>
              <site name="tip" pos="{arm.tool} 0 0" size=".003"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="switch" pos=".624 {offset} .50">
      <joint name="key" type="slide" axis="1 0 0" stiffness="155" damping="1.8"
             armature="0" range="0 .007"/>
      <geom type="box" size=".004 .008 .008" mass=".016" contype="2" conaffinity="1"
            solref=".006 1" rgba=".9 .7 .1 1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="yaw" kp="180" kv="10"/>
    <position joint="shoulder" kp="240" kv="13"/>
    <position joint="elbow" kp="180" kv="7"/>
    <position joint="pitch" kp="48" kv="1.8"/>
    <position joint="roll" kp="12" kv=".6"/>
  </actuator>
</mujoco>"""
