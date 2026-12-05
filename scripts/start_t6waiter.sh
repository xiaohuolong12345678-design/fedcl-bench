#!/bin/bash
setsid nohup scripts/t6_after_driver.sh > /dev/null 2>&1 &
echo "t6 waiter launched $!"
