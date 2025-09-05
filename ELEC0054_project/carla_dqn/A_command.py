from configure_carla import configure_world

world = configure_world(host="localhost", port=2000, map_name="Town04", sync=False, delta=0.05)

# cd E:\CARLA_0.9.15\WindowsNoEditor
# cd E:\CARLA_0.9.15\WindowsNoEditor\PythonAPI\examples

# # 训练常用：无渲染 + 低画质 + 端口2000
# .\run_carla.ps1 -Offscreen -Quality Low -Port 2000

# # 可视化调试：有窗口渲染 + 低画质
# .\run_carla.ps1 -Offscreen:$false -Quality Low
# .\run_carla.ps1 -Offscreen:$false -Quality High

# 命令拼接
# E: & cd E:/CARLA_0.9.15/WindowsNoEditor & powershell .\run_carla.ps1 -Offscreen:$false -Quality Low & D: & cd D:/ELEC0054_project/carla_dqn/z_for_test & python spawn_npcs.py
