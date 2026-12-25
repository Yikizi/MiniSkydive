"""The power guard stops the command, not a Python method with the same name."""
import pytest

from skydive_agent.actions.bash_tool import check_bash_safety


@pytest.mark.parametrize("command", ["pool.shutdown(); time.sleep(.7)", "pool.shutdown(wait=False)", "server.shutdown()"])
def test_methods_are_fine(command):
    assert check_bash_safety(command) is None


@pytest.mark.parametrize("command", [
    "sudo shutdown -h now", "/sbin/shutdown -r now", "./shutdown", "echo x; halt", "reboot", "os.system('shutdown -h now')",
    "subprocess.run(['shutdown'])", "pool.shutdown(); os.system('reboot')", "x=1.;shutdown(1)",
])
def test_commands_are_still_stopped(command):
    assert check_bash_safety(command) == "system power command"
