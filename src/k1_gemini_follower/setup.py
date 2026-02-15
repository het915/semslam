from setuptools import setup

package_name = 'k1_gemini_follower'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Het Patel',
    maintainer_email='het@example.com',
    description='Stub package',
    license='Apache-2.0',
    entry_points={},
)
