if __name__ == '__main__':
    import os
    from pathlib import Path

    os.chdir(Path(__file__).resolve().parent)
    from config import config
    from ok import OK
    from src.personal_startup import configure_personal_updates, finish_personal_startup

    configure_personal_updates(Path(__file__).resolve().parent)
    config = config
    config['debug'] = True
    # config['click_screenshots_folder'] = "click_screenshots"  # debug用 点击后截图文件夹]
    ok = OK(config)
    finish_personal_startup(Path(__file__).resolve().parent)
    ok.start()
