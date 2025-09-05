import carla
c = carla.Client('localhost', 2000); c.set_timeout(10)
print(c.get_available_maps())
#输出carla 内置地图列表