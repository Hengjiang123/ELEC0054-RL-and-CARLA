import carla
import time
import keyboard  # pip install keyboard

def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(5.0)

    world = client.get_world()
    spectator = world.get_spectator()

    print("脚本已启动，在 CarlaUE4 窗口中自由移动视角。")
    print("按下 'P' 键将打印 Spectator 的坐标和 Yaw 值。")
    try:
        while True:
            if keyboard.is_pressed("p"):
                transform = spectator.get_transform()
                loc = transform.location
                yaw = transform.rotation.yaw
                print(f"Spectator -> x={loc.x:.2f}, y={loc.y:.2f}, z={loc.z:.2f}, yaw={yaw:.2f}")
                time.sleep(0.3)  # 避免按住P时疯狂打印
    except KeyboardInterrupt:
        print("\n退出。")

if __name__ == "__main__":
    main()
