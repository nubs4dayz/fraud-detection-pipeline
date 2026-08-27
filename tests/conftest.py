import os

# Local-mode Spark tests need a JVM; point at the brew-installed keg-only JDK
# unless the environment already provides one.
os.environ.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@17")

# testcontainers derives the socket to mount into Ryuk from DOCKER_HOST, which
# under colima points at a host path that doesn't exist inside the VM. The
# in-VM socket is always /var/run/docker.sock.
os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")
