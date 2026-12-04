import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import carla

from carla_control import carla_client
from carla_control.environment import EnvironmentConfig


class EnvironmentConfigTests(unittest.TestCase):
    def test_yaml_weather_time_and_light_groups(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "env.yaml"
            path.write_text(
                'map: Town10HD_Opt\nweather_preset: ClearNoon\ntime_of_day: "00:00"\n'
                'weather: {cloudiness: 75.0}\nlights: {street: true, building: false}\n',
                encoding="utf-8",
            )
            config = EnvironmentConfig.load(path)
        self.assertEqual(config.map, "Town10HD_Opt")
        world = Mock()
        manager = world.get_lightmanager.return_value
        manager.get_all_lights.side_effect = lambda group: [group]
        original = carla.WeatherParameters.ClearNoon.cloudiness
        config.apply(world)
        weather = world.set_weather.call_args.args[0]
        self.assertAlmostEqual(weather.sun_altitude_angle, -60.0)
        self.assertAlmostEqual(weather.cloudiness, 75.0)
        self.assertEqual(carla.WeatherParameters.ClearNoon.cloudiness, original)
        manager.set_day_night_cycle.assert_called_once_with(False)
        manager.turn_on.assert_called_once_with([carla.LightGroup.Street])
        manager.turn_off.assert_called_once_with([carla.LightGroup.Building])

    def test_empty_environment_does_not_change_live_settings(self):
        world = Mock()
        EnvironmentConfig().apply(world)
        self.assertEqual(world.mock_calls, [])

    def test_invalid_environment(self):
        for values in ({"time_of_day": "25:00"}, {"weather_preset": "Bogus"},
                       {"weather": {"bogus": 10}}, {"lights": {"street": 1}},
                       {"lights": {"street": True}, "day_night_cycle": True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                EnvironmentConfig(**values)

    def test_same_map_is_not_reloaded_and_different_map_is_loaded(self):
        client = carla_client()
        client.carla_client = Mock()
        world = client.carla_client.get_world.return_value
        world.get_map.return_value = SimpleNamespace(name="Carla/Maps/Town10HD_Opt")
        client.start_client("Town10HD_Opt")
        self.assertIs(client.carla_world, world)
        client.carla_client.load_world.assert_not_called()
        client.start_client("Town03_Opt")
        client.carla_client.load_world.assert_called_once_with("Town03_Opt")
        self.assertIs(client.carla_world, client.carla_client.load_world.return_value)
