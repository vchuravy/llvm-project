# Like the other example plugins, only built where a plugin can resolve its
# flang symbols against `flang -fc1` when it is loaded (not on Windows, which
# would need e.g. `PLUGIN_TOOL`). Nothing is linked in on purpose.
if (NOT WIN32)
  add_llvm_example_library(flangDirectivesPlugin
      MODULE
      DirectivesPlugin.cpp
  )
endif()
